"""Equivalent Fourier attention with scaling/bias moved into projections."""
from encoder_algebra import AlgebraAttention, fold_attention_constants
from fourier_attention import FourierAttention


class ScaledFourierAttention(FourierAttention):
    def __init__(self, source, norm, capacity, scale_query=False, fold_relative_bias=False):
        super().__init__(source, norm, capacity)
        self.score_scale = 128**-0.5
        self.relative_bias_folded = False
        fold_attention_constants(self, scale_query, fold_relative_bias)

    # This forward observes score_scale/relative_bias_folded. The inherited
    # LayoutAttention forward always applies the original explicit constants.
    forward = AlgebraAttention.forward
