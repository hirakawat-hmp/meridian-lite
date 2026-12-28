"""GPU なしで速く動く MMM。

本家 Meridian なしで使う入口が init()、fit()、load()。本家を使うコードの推定だけを速くするのが
install()。import だけでは本家を読み込まない。読み込むのは install() を呼んだとき。
"""

from ._standalone import ConvergenceWarning, Model, Report, fit, init, load

__all__ = [
    "ConvergenceWarning", "Model", "Report", "fit", "init", "install", "load", "uninstall",
]

SUPPORTED_MERIDIAN = ("2.3.0",)
_original = None


def install(fallback="warn"):
    """これ以降に作るモデルの sample_posterior() を差し替える。

    Args:
      fallback: Rust 版が対応していない設定のときの動き。"warn" は理由を警告して本家で計算し、
        "error" は NotImplementedError を出す。
    """
    global _original
    if fallback not in ("warn", "error"):
        raise ValueError(f'fallback は "warn" か "error" です: {fallback!r}')
    try:
        from meridian.model import posterior_sampler
        from meridian.version import __version__
    except ModuleNotFoundError as e:
        if e.name != "meridian":
            raise
        raise ModuleNotFoundError(
            f"install() は本家の推定を差し替えるので、google-meridian=={SUPPORTED_MERIDIAN[0]} が"
            "要ります。本家なしで使うときは fit() を呼んでください",
            name=e.name,
        ) from None

    if __version__ not in SUPPORTED_MERIDIAN:
        raise RuntimeError(
            f"meridian_lite は Meridian {', '.join(SUPPORTED_MERIDIAN)} だけに対応しています"
            f"(今の版: {__version__})"
        )
    from .sampler import FastPosteriorSampler

    FastPosteriorSampler.fallback = fallback
    if posterior_sampler.PosteriorMCMCSampler is not FastPosteriorSampler:
        _original = posterior_sampler.PosteriorMCMCSampler
        posterior_sampler.PosteriorMCMCSampler = FastPosteriorSampler


def uninstall():
    """本家の推定に戻す。"""
    global _original
    if _original is not None:
        from meridian.model import posterior_sampler

        posterior_sampler.PosteriorMCMCSampler = _original
        _original = None
