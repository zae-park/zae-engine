import inspect
import threading
import warnings
from contextlib import nullcontext
from functools import partial
from typing import Type, Sequence, Union

import torch
import torch.nn as nn


class _ScaledDotProduct:
    """
    Make the layers of PyTorch use scaled_dot_product_attention for inference with a mask.

    Their own inference path is slower with a mask, never uses flash or memory-efficient attention for it, and returns
    NaN for samples that are padding only. PyTorch has one switch for the whole process, so uses are counted, and the
    last one to end restores the setting.
    """

    def __init__(self):
        self._lock, self._users, self._previous = threading.Lock(), 0, True

    def __enter__(self):
        with self._lock:
            if self._users == 0:
                self._previous = torch.backends.mha.get_fastpath_enabled()
                torch.backends.mha.set_fastpath_enabled(False)
            self._users += 1

    def __exit__(self, *_):
        with self._lock:
            self._users -= 1
            if self._users == 0:
                torch.backends.mha.set_fastpath_enabled(self._previous)


_scaled_dot_product = _ScaledDotProduct()


def _causal_mask(length: int, mask: torch.Tensor, padding: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """The mask that hides later positions, combined with ``mask`` and of the same kind as the other masks."""
    causal = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
    if mask is None:
        if padding is None or padding.dtype == torch.bool:
            return causal
        mask = torch.zeros(length, length, dtype=padding.dtype, device=x.device)
    return mask | causal if mask.dtype == torch.bool else mask.masked_fill(causal, float("-inf"))


class TransformerBase(nn.Module):
    """
    A flexible Transformer model that supports both encoder-only and encoder-decoder architectures.

    Parameters
    ----------
    encoder_embedding : nn.Module
        The embedding layer for the encoder input.
    decoder_embedding : nn.Module, optional
        The embedding layer for the decoder input. If not provided, encoder_embedding is used for both encoder and decoder.
    encoder : nn.Module, optional
        The encoder module, called with src_mask and src_key_padding_mask. Defaults to nn.Identity(), which returns the
        embeddings.
    decoder : nn.Module, optional
        The decoder module. If None, the model operates as an encoder-only model (e.g., BERT). Otherwise, uses a decoder (e.g., for translation models).

    Notes
    -----
    - If `decoder` is None, the model acts as an encoder-only transformer (similar to BERT).
    - If `decoder` is provided, the model functions as an encoder-decoder transformer (e.g., for translation tasks).
    - The forward pass adjusts based on the presence of the decoder.

    Methods
    -------
    forward(src, tgt=None, src_mask=None, tgt_mask=None, src_key_padding_mask=None, tgt_key_padding_mask=None)
        Forward pass through the model. If `tgt` and `decoder` are provided, both encoder and decoder are used. Otherwise, only the encoder is applied.

    Examples
    --------
    >>> import torch
    >>> from torch import nn
    >>> from zae_engine.models import TransformerBase
    >>> from zae_engine.models.builds.transformer import EncoderBase
    >>> encoder = EncoderBase(d_model=32, num_layers=2, num_heads=4, dim_feedforward=64)
    >>> model = TransformerBase(nn.Embedding(100, 32), encoder=encoder)
    >>> tokens = torch.randint(1, 100, (2, 10))
    >>> model(tokens).shape
    torch.Size([2, 10, 32])
    >>> padding = torch.zeros(2, 10, dtype=torch.bool)
    >>> padding[0, 7:] = True  # ignore the last three tokens of the first sample
    >>> model(tokens, src_key_padding_mask=padding).shape
    torch.Size([2, 10, 32])
    """

    def __init__(
        self,
        encoder_embedding: nn.Module,
        decoder_embedding: nn.Module = None,
        encoder: nn.Module = nn.Identity(),
        decoder: nn.Module = None,  # Set decoder to None by default
    ):
        super().__init__()
        self.encoder_embedding = encoder_embedding
        # If no decoder_embedding is provided, use encoder_embedding for both
        self.decoder_embedding = decoder_embedding
        self.encoder = encoder
        self.decoder = decoder

    def forward(
        self,
        src,
        tgt=None,
        src_mask=None,
        tgt_mask=None,
        src_key_padding_mask=None,
        tgt_key_padding_mask=None,
        memory_mask=None,
        src_is_causal=False,
        tgt_is_causal=False,
    ):
        """
        Forward pass through the Transformer model.

        Parameters
        ----------
        src : torch.Tensor
            The input tensor representing the source sequence (e.g., for BERT-style models). Shape: (batch_size, seq_len).
        tgt : torch.Tensor, optional
            The input tensor representing the target sequence (for models with a decoder). Shape: (batch_size, seq_len).
        src_mask : torch.Tensor, optional
            Source mask for masking certain positions in the encoder input.
        tgt_mask : torch.Tensor, optional
            Target mask for masking certain positions in the decoder input.
        src_key_padding_mask : torch.Tensor, optional
            Mask for padding tokens in the source sequence.
        tgt_key_padding_mask : torch.Tensor, optional
            Mask for padding tokens in the target sequence.
        memory_mask : torch.Tensor, optional
            Mask for the attention of the target to the encoder output. Shape: (tgt_len, src_len).
        src_is_causal : bool, optional
            Passed to the encoder as ``is_causal`` if True. Default is False.
        tgt_is_causal : bool, optional
            Passed to the decoder as ``tgt_is_causal`` if True. Default is False.

        Returns
        -------
        torch.Tensor
            The output of the decoder if there is one and `tgt` is given. Otherwise, the output of the encoder.
        """
        # Apply embeddings to source and target sequences
        encoded = self.encoder_embedding(src)
        if not isinstance(self.encoder, nn.Identity):
            # Other encoders and decoders may not have these arguments.
            causal = {"is_causal": True} if src_is_causal else {}
            encoded = self.encoder(encoded, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask, **causal)

        # If a decoder exists, apply decoder embedding and pass through the decoder
        if self.decoder is not None and tgt is not None:
            if self.decoder_embedding is not None:
                tgt_embed = self.decoder_embedding(tgt)
            else:
                tgt_embed = self.encoder_embedding(tgt)
            causal = {"tgt_is_causal": True} if tgt_is_causal else {}
            out = self.decoder(
                tgt_embed,
                encoded,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=src_key_padding_mask,
                **causal,
            )
            return out
        else:
            # If no decoder, only pass through the encoder
            return encoded


class BertBase(nn.Module):
    """
    BertBase is a specialized version of TransformerBase, including a pooler for processing the [CLS] token.

    This class adds a pooler layer that processes the first token ([CLS]) from the encoder output, similar to the
    original BERT architecture. If a hidden dimension is provided during initialization, the pooler will be applied.
    Otherwise, only the encoder output is returned.

    Parameters
    ----------
    encoder_embedding : nn.Module
        The embedding layer for the encoder input.
    encoder : nn.Module
        The encoder module responsible for transforming the input sequence.
    dim_hidden : int, optional
        The hidden dimension used by the pooler layer. If provided, a pooler layer will be applied to the [CLS] token
        (first token) of the encoder output. Otherwise, only the encoder output is returned.
    sep_token_id : int, optional
        The ID representing the [SEP] token, used to identify sentence boundaries. The default value is 102, which
        is the standard for Hugging Face's BERT tokenizer. In BERT, the [SEP] token separates different sentences
        or segments, and is expected to be present once or twice in the input. An error will be raised if more than
        two [SEP] tokens are found in the input.

    Notes
    -----
    - The default value for `sep_token_id` is 102, which corresponds to the [SEP] token in Hugging Face's pre-trained
      BERT models. This token is used to separate sentences or indicate the end of a sentence. If you are using a different
      tokenizer or model, you may need to adjust this value accordingly.
    - If `input_sequence` is precomputed embeddings (dtype is float), the embedding layer is skipped, and
      `position_ids` and `token_type_ids` are not generated, as these are already embedded.

    Methods
    -------
    forward(input_sequence, src_mask=None, src_key_padding_mask=None)
        Performs the forward pass. If a hidden dimension (dim_hidden) is provided, the pooler is applied to the
        [CLS] token. Otherwise, it returns the encoder output as-is.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.models import BertBase
    >>> from zae_engine.models.builds.transformer import EncoderBase
    >>> from zae_engine.models.foundations.bert import BertEmbedding
    >>> embedding = BertEmbedding(vocab_size=100, max_len=64, dim_embedding=32)
    >>> encoder = EncoderBase(d_model=32, num_layers=2, num_heads=4, dim_feedforward=64)
    >>> model = BertBase(embedding, encoder, sep_token_id=2, dim_hidden=32)
    >>> model(torch.randint(3, 100, (2, 10))).shape
    torch.Size([2, 32])
    """

    def __init__(self, encoder_embedding: nn.Module, encoder: nn.Module, sep_token_id: int = 102, **kwargs):
        super().__init__()
        self.encoder_embedding = encoder_embedding
        self.encoder = encoder
        self.sep_token_id = sep_token_id
        self.dim_hidden = kwargs.get("dim_hidden", None)
        if self.dim_hidden:
            self.pool_dense = nn.Linear(self.dim_hidden, self.dim_hidden)
            self.pool_activation = nn.Tanh()

    def forward(self, input_sequence: torch.Tensor, src_mask=None, src_key_padding_mask=None):
        """
        Forward pass through the BERT model with an optional pooler.

        If a hidden dimension is provided, the pooler is applied to the first token of the encoder output.
        Otherwise, the encoder output is returned as-is.

        Parameters
        ----------
        input_sequence : torch.Tensor
            The input tensor representing either input_ids (token IDs) or input embeddings.
            If dtype is int, it is assumed to be token IDs (input_ids).
            If dtype is float, it is assumed to be precomputed embeddings (inputs_embeds), and the embedding layer
            is skipped. In this case, `position_ids` and `token_type_ids` are not generated.
        src_mask : torch.Tensor, optional
            Mask of the attention between positions, the same for all samples. Shape: (seq_len, seq_len), or
            (batch_size * num_heads, seq_len, seq_len) for one mask per sample and head.
        src_key_padding_mask : torch.Tensor, optional
            Mask for padding tokens in the source sequence. Shape: (batch_size, seq_len).

        Returns
        -------
        torch.Tensor
            If dim_hidden is provided, returns the pooled output from the [CLS] token. Otherwise, returns the
            encoder output for the entire sequence. Shape: (batch_size, dim_hidden) if pooled, or
            (batch_size, seq_len, dim_hidden) if not.
        """

        if torch.is_floating_point(input_sequence):
            # input_sequence is precomputed embeddings (inputs_embeds), skip embedding layer
            input_embeds = input_sequence
        else:
            # input_sequence is token IDs (input_ids), generate position_ids and token_type_ids
            batch_size, seq_len = input_sequence.size()

            # Generate position_ids: [batch_size, seq_len]
            position_ids = (
                torch.arange(seq_len, dtype=torch.long, device=input_sequence.device).unsqueeze(0).repeat(batch_size, 1)
            )

            # Generate token_type_ids: [batch_size, seq_len]
            token_type_ids = self._generate_token_type_ids(input_sequence.tolist()).to(input_sequence.device)

            # Pass input_ids, position_ids, and token_type_ids to embedding layer
            input_embeds = self.encoder_embedding(input_sequence, position_ids, token_type_ids)

        # Pass through the encoder
        encoded_output = self.encoder(input_embeds, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask)

        # Apply pooling if a hidden dimension is specified
        if self.dim_hidden:
            cls_tkn = encoded_output[:, 0]  # Extract the first token ([CLS] token)
            return self.pool_activation(self.pool_dense(cls_tkn))

        return encoded_output

    def _generate_token_type_ids(self, input_sequences: list) -> torch.Tensor:
        """
        Generate token_type_ids for each sequence in the batch based on the presence of [SEP] tokens.

        Parameters
        ----------
        input_sequences : list[list[int]]
            The list of token ID sequences (batch of sequences) from which token_type_ids are generated.

        Returns
        -------
        torch.Tensor
            A tensor of token_type_ids where 0 represents the first sentence, and 1 represents the second sentence.

        Raises
        ------
        ValueError
            If more than two [SEP] tokens are present in any sequence.
        """
        token_type_ids_batch = []

        for input_sequence in input_sequences:
            token_type_ids = torch.zeros(len(input_sequence), dtype=torch.long)

            sep_indices = [i for i, token_id in enumerate(input_sequence) if token_id == self.sep_token_id]

            if len(sep_indices) > 2:
                raise ValueError(f"Input sequence contains more than two [SEP] tokens: {len(sep_indices)} found.")

            if len(sep_indices) == 2:
                # First sentence is before the first [SEP], second sentence is after the first [SEP]
                token_type_ids[sep_indices[0] + 1 :] = 1
            elif len(sep_indices) == 1:
                # Second sentence starts after the [SEP]
                token_type_ids[sep_indices[0] + 1 :] = 1

            token_type_ids_batch.append(token_type_ids)

        # Stack the token_type_ids for each sequence in the batch to form a tensor of shape [batch_size, seq_len]
        return torch.stack(token_type_ids_batch)


class CoderBase(nn.Module):
    """
    Base class for both Encoder and Decoder that defines the core structure of the transformer layers.

    Parameters
    ----------
    d_model : int
        The dimension of the embedding space (output size of each layer).
    num_layers : int
        The number of layers in the encoder/decoder.
    layer_factory : nn.Module, optional
        Custom layer module. Defaults to `nn.TransformerEncoderLayer` for encoders and `nn.TransformerDecoderLayer` for decoders.
    # norm_layer : str or nn.Module, optional
    #     The normalization layer to apply. Can be a string or custom `nn.Module`. Default is 'LayerNorm'.
    dim_feedforward : int, optional
        The dimension of the feedforward network. Default is 2048.
    dropout : float, optional
        Dropout rate for regularization. Default is 0.1.
    num_heads : int, optional
        Number of attention heads in multi-head attention. Default is 8.
    factory_kwargs : dict, optional
        Additional arguments to pass to `layer_factory` when creating layers. `batch_first` is True unless given
        here or in a `functools.partial`, if the factory has this parameter.
    """

    def __init__(
        self,
        d_model: int,
        num_layers: int,
        layer_factory: Type[nn.Module] = nn.TransformerEncoderLayer,
        # norm_layer: Union[str, nn.Module] = "LayerNorm",
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        num_heads: int = 8,
        **factory_kwargs,
    ):
        super(CoderBase, self).__init__()
        self.d_model = d_model
        chosen = "batch_first" in {
            **(layer_factory.keywords if isinstance(layer_factory, partial) else {}),
            **factory_kwargs,
        }
        if not chosen and "batch_first" in inspect.signature(layer_factory).parameters:
            # The layers of PyTorch would otherwise treat the batch as the sequence.
            factory_kwargs["batch_first"] = True

        # Create layers using the provided layer factory
        self.layers = nn.ModuleList(
            [
                layer_factory(
                    d_model=d_model, nhead=num_heads, dim_feedforward=dim_feedforward, dropout=dropout, **factory_kwargs
                )
                for _ in range(num_layers)
            ]
        )
        if not chosen and any(map(self._is_sequence_first, self.layers)):
            # Factories with **kwargs do not show whether they accept batch_first.
            warnings.warn(
                "The layers of layer_factory treat the first axis as the sequence, but inputs have the batch first. "
                "Pass batch_first=True if the factory accepts it, or batch_first=False to keep this.",
                stacklevel=3,
            )

    @staticmethod
    def _is_torch_layer(layer: nn.Module) -> bool:
        """Whether a layer uses a forward method of PyTorch."""
        return type(layer).forward in (nn.TransformerEncoderLayer.forward, nn.TransformerDecoderLayer.forward)

    @classmethod
    def _is_sequence_first(cls, layer: nn.Module) -> bool:
        """Whether a layer uses a forward method of PyTorch with the sequence first. Others may transpose the input."""
        return cls._is_torch_layer(layer) and not getattr(getattr(layer, "self_attn", None), "batch_first", True)

    def _run(self, x, *args, causal: str = None, mask_name: str, padding_name: str, **masks):
        """Apply the layers. ``causal`` is the name of the argument for the hint that the mask is causal, if it is."""
        hint = {}
        if causal is not None and len(self.layers):
            length = x.size(0) if self._is_sequence_first(self.layers[0]) else x.size(-2)
            # With this hint alone, PyTorch needs no mask and can use flash attention.
            hint = {causal: True} if masks[mask_name] is None else hint
            masks[mask_name] = _causal_mask(length, masks[mask_name], masks[padding_name], x)

        masked = masks[mask_name] is not None or masks[padding_name] is not None
        for layer in self.layers:
            known = self._is_torch_layer(layer)
            # The compiler never uses the inference path of PyTorch, and cannot follow the switch.
            switch = known and masked and not layer.training and not torch.compiler.is_compiling()
            with _scaled_dot_product if switch else nullcontext():
                x = layer(x, *args, **masks, **(hint if known else {}))
        return x

    def _get_norm_layer(self, norm_type):
        """
        Returns the appropriate normalization layer based on user input.
        """
        if isinstance(norm_type, nn.Module):
            return norm_type
        elif norm_type == "LayerNorm":
            return nn.LayerNorm(self.d_model)
        elif norm_type == "BatchNorm1d":
            return nn.BatchNorm1d(self.d_model)
        elif norm_type == "InstanceNorm1d":
            return nn.InstanceNorm1d(self.d_model)
        elif norm_type == "GroupNorm":
            return nn.GroupNorm(8, self.d_model)
        else:
            raise ValueError(f"Unsupported norm layer type: {norm_type}")


class EncoderBase(CoderBase):
    """
    Encoder class that builds on CoderBase for encoding the input sequences.

    Parameters
    ----------
    d_model : int
        The dimension of the embedding space (output size of each layer).
    num_layers : int
        The number of layers in the encoder.
    layer_factory : nn.Module, optional
        Custom layer module. Defaults to `nn.TransformerEncoderLayer`.
    # norm_layer : str or nn.Module, optional
    #     The normalization layer to apply. Can be a string or custom `nn.Module`. Default is 'LayerNorm'.
    dim_feedforward : int, optional
        The dimension of the feedforward network. Default is 2048.
    dropout : float, optional
        Dropout rate for regularization. Default is 0.1.
    num_heads : int, optional
        Number of attention heads in multi-head attention. Default is 8.
    factory_kwargs : dict, optional
        Additional arguments to pass to `layer_factory` when creating layers. `batch_first` is True unless given
        here or in a `functools.partial`, if the factory has this parameter.
    """

    def __init__(
        self,
        d_model: int,
        num_layers: int,
        layer_factory: Type[nn.Module] = nn.TransformerEncoderLayer,
        # norm_layer: Union[str, nn.Module] = "LayerNorm",
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        num_heads: int = 8,
        **factory_kwargs,
    ):
        super(EncoderBase, self).__init__(
            d_model, num_layers, layer_factory, dim_feedforward, dropout, num_heads, **factory_kwargs
        )

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        """
        Forward pass through the encoder.

        Parameters
        ----------
        src : torch.Tensor
            The input tensor representing the source sequence. Shape: (batch_size, seq_len, d_model).
        src_mask : torch.Tensor, optional
            A mask tensor to prevent attention to certain positions in the source sequence.
        src_key_padding_mask : torch.Tensor, optional
            A mask tensor to prevent attention to padding tokens in the source sequence.
        is_causal : bool, optional
            If True, no position sees later ones, in addition to the given masks. Without other masks, PyTorch can
            then use flash attention. Default is False.

        Returns
        -------
        torch.Tensor
            The encoded output of the source sequence. Shape: (batch_size, seq_len, d_model).
        """

        # Pass the source sequence through each encoder layer
        return self._run(
            src,
            causal="is_causal" if is_causal else None,
            mask_name="src_mask",
            padding_name="src_key_padding_mask",
            src_mask=src_mask,
            src_key_padding_mask=src_key_padding_mask,
        )


class DecoderBase(CoderBase):
    """
    Decoder class that builds on CoderBase for decoding sequences based on the encoder's memory.

    Parameters
    ----------
    d_model : int
        The dimension of the embedding space (output size of each layer).
    num_layers : int
        The number of layers in the decoder.
    layer_factory : nn.Module, optional
        Custom layer module. Defaults to `nn.TransformerDecoderLayer`.
    norm_layer : str or nn.Module, optional
        The normalization layer to apply. Can be a string or custom `nn.Module`. Default is 'LayerNorm'.
    dim_feedforward : int, optional
        The dimension of the feedforward network. Default is 2048.
    dropout : float, optional
        Dropout rate for regularization. Default is 0.1.
    num_heads : int, optional
        Number of attention heads in multi-head attention. Default is 8.
    factory_kwargs : dict, optional
        Additional arguments to pass to `layer_factory` when creating layers. `batch_first` is True unless given
        here or in a `functools.partial`, if the factory has this parameter.
    """

    def __init__(
        self,
        d_model: int,
        num_layers: int,
        layer_factory: Type[nn.Module] = nn.TransformerDecoderLayer,
        # norm_layer: Union[str, nn.Module] = "LayerNorm",
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        num_heads: int = 8,
        **factory_kwargs,
    ):
        super(DecoderBase, self).__init__(
            d_model, num_layers, layer_factory, dim_feedforward, dropout, num_heads, **factory_kwargs
        )

    def forward(
        self,
        tgt,
        memory,
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
        tgt_is_causal=False,
    ):
        """
        Forward pass through the decoder.

        Parameters
        ----------
        tgt : torch.Tensor
            The input tensor representing the target sequence. Shape: (batch_size, seq_len, d_model).
        memory : torch.Tensor
            The encoded memory output from the encoder. Shape: (batch_size, seq_len_src, d_model).
        tgt_mask : torch.Tensor, optional
            A mask tensor to prevent attention to certain positions in the target sequence.
        memory_mask : torch.Tensor, optional
            A mask tensor to prevent attention to certain positions in the memory sequence (from the encoder).
        tgt_key_padding_mask : torch.Tensor, optional
            A mask tensor to prevent attention to padding tokens in the target sequence.
        memory_key_padding_mask : torch.Tensor, optional
            A mask tensor to prevent attention to padding tokens in the memory sequence.
        tgt_is_causal : bool, optional
            If True, no position of the target sees later ones, in addition to the given masks. Without other masks
            of the target, PyTorch can then use flash attention. Default is False.

        Returns
        -------
        torch.Tensor
            The decoded output of the target sequence. Shape: (batch_size, seq_len_tgt, d_model).
        """

        # Pass the target sequence through each decoder layer
        return self._run(
            tgt,
            memory,
            causal="tgt_is_causal" if tgt_is_causal else None,
            mask_name="tgt_mask",
            padding_name="tgt_key_padding_mask",
            tgt_mask=tgt_mask,
            memory_mask=memory_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
