"""Choose a block, write the task step, and train with add-ons."""
import torch
import torch.nn.functional as F

from zae_engine.models import CNNBase
from zae_engine.nn_night import BasicBlock
from zae_engine.trainer import Trainer
from zae_engine.trainer.addons import PrecisionMixerAddon


class Classifier(Trainer):
    def train_step(self, batch):
        image, label = batch
        logits = self.model(image)
        return {"loss": F.cross_entropy(logits, label)}

    test_step = train_step


model = CNNBase(BasicBlock, ch_in=3, ch_out=2, width=8, layers=[1, 1])
optimizer = torch.optim.AdamW(model.parameters())
images, labels = torch.randn(8, 3, 32, 32), torch.arange(8) % 2

MyTrainer = Classifier.add_on(PrecisionMixerAddon)
trainer = MyTrainer(model, torch.device("cpu"), "train", optimizer)
trainer.run(n_epoch=2, loader=[(images, labels)])
