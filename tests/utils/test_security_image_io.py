"""Offline security regressions for the external image boundary."""

from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image, UnidentifiedImageError

import zae_engine
from zae_engine.utils.io import image_from_url, _ImageRedirectHandler


class Response(BytesIO):
    def __init__(self, data, url="https://example.invalid/image"):
        super().__init__(data)
        self.url = url

    def geturl(self):
        return self.url


def image_bytes(fmt="PNG", frames=1):
    target = BytesIO()
    first = Image.new("RGB", (4, 3), "red")
    if frames > 1:
        first.save(target, format=fmt, save_all=True, append_images=[Image.new("RGB", (4, 3), "blue")])
    else:
        first.save(target, format=fmt)
    return target.getvalue()


def fake_response(**kwargs):
    return patch("zae_engine.utils.io.urllib.request.build_opener", **kwargs)


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "GIF", "TIFF"])
def test_static_image_validates_and_returns_decoded(fmt, tmp_path):
    payload = image_bytes(fmt)
    with fake_response() as build:
        build.return_value.open.return_value = Response(payload)
        img = image_from_url("https://example.invalid/image", timeout=2)
        assert img.size == (4, 3) and img.format == fmt
        img.close()
        build.return_value.open.assert_called_once_with("https://example.invalid/image", timeout=2)
        build.return_value.open.return_value = Response(payload)
        dst = tmp_path / "output.png"
        assert image_from_url("https://example.invalid/image", dst) is None
        assert dst.read_bytes() == payload


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.invalid/a", "https://user@host/a"])
def test_non_http_or_credentials_rejected_without_network(url):
    with patch("zae_engine.utils.io.urllib.request.build_opener") as build:
        with pytest.raises(ValueError):
            image_from_url(url)
        build.assert_not_called()


def test_redirect_to_non_http_rejected():
    with pytest.raises(ValueError):
        _ImageRedirectHandler().redirect_request(None, None, 302, "Redirect", {}, "file:///etc/passwd")


@pytest.mark.parametrize("limits", [{"max_bytes": 0}, {"max_pixels": -1}, {"timeout": float("inf")}])
def test_invalid_limits_rejected_before_request(limits):
    with patch("zae_engine.utils.io.urllib.request.build_opener") as build:
        with pytest.raises(ValueError):
            image_from_url("https://example.invalid/image", **limits)
        build.assert_not_called()


def test_bounded_download_and_untouched_destination(tmp_path):
    payload = image_bytes()
    dest = tmp_path / "image.png"
    dest.write_bytes(b"keep")
    with fake_response() as build:
        build.return_value.open.return_value = Response(payload)
        with pytest.raises(ValueError, match="max_bytes"):
            image_from_url("https://example.invalid/image", dest, max_bytes=10)
        assert dest.read_bytes() == b"keep"


def test_pixel_and_frame_limits():
    with fake_response() as build:
        build.return_value.open.return_value = Response(image_bytes())
        with pytest.raises(ValueError, match="max_pixels"):
            image_from_url("https://example.invalid/image", max_pixels=10)
        build.return_value.open.return_value = Response(image_bytes("GIF", frames=2))
        with pytest.raises(ValueError, match="Multi-frame"):
            image_from_url("https://example.invalid/image")


def test_invalid_bytes_never_saved(tmp_path):
    dest = tmp_path / "image.png"
    with fake_response() as build:
        build.return_value.open.return_value = Response(b"not an image")
        with pytest.raises(UnidentifiedImageError):
            image_from_url("https://example.invalid/image", dest)
        assert not dest.exists()


@pytest.mark.parametrize("save", [False, True])
def test_int32_min_pixels_rejected(tmp_path, save):
    """CVE-2026-137940: these pixels can crash the process in ImageMath division."""

    def tiff(value):
        target = BytesIO()
        image = Image.new("I", (2, 1))
        image.putpixel((1, 0), value)
        image.save(target, format="TIFF")
        return target.getvalue()

    dest = tmp_path / "image.tiff"
    with fake_response() as build:
        build.return_value.open.return_value = Response(tiff(-(2**31)))
        with pytest.raises(ValueError, match="INT32_MIN"):
            image_from_url("https://example.invalid/image", dest if save else None)
        assert not dest.exists()
        build.return_value.open.return_value = Response(tiff(-(2**31) + 1))
        with image_from_url("https://example.invalid/image") as image:
            assert image.mode == "I" and image.getpixel((1, 0)) == -(2**31) + 1


def test_package_does_not_use_imagemath():
    root = Path(zae_engine.__file__).parent
    assert not [p for p in root.rglob("*.py") if "ImageMath." in p.read_text(encoding="utf-8")]


def test_failed_write_keeps_the_previous_file(tmp_path):
    dst = tmp_path / "output.png"
    dst.write_bytes(b"previous")
    with fake_response() as build, patch("os.replace", side_effect=OSError("disk full")):
        build.return_value.open.return_value = Response(image_bytes())
        with pytest.raises(OSError, match="disk full"):
            image_from_url("https://example.invalid/image", dst)
    assert dst.read_bytes() == b"previous" and list(tmp_path.iterdir()) == [dst]
