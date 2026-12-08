"""Matplotlib audit renderer: fixed saved canvas, pixel contribution per artist."""
import io
import numpy as np
from PIL import Image


def figure_visibility(fig, save_kwargs=None, max_artists=2000):
    from matplotlib.text import Text
    from matplotlib.lines import Line2D
    from matplotlib.collections import Collection
    from matplotlib.patches import Patch
    from matplotlib.image import AxesImage
    from matplotlib.figure import Figure
    kwargs = dict(save_kwargs or {})
    for key in ('fname', 'format', 'backend', 'metadata', 'pil_kwargs'):
        kwargs.pop(key, None)
    original_save = Figure.savefig
    def render():
        data = io.BytesIO()
        original_save(fig, data, format='png', **kwargs)
        return np.asarray(Image.open(data).convert('RGB'))
    # Capture the exact crop computed by savefig's print renderer at export
    # DPI, including bbox_extra_artists and constrained-layout padding. A crop
    # recomputed with canvas.draw() can differ by one pixel or several pixels.
    import matplotlib._tight_bbox as tight_bbox
    crops=[];adjust=tight_bbox.adjust_bbox
    def capture_crop(figure,bbox,renderer,fixed_dpi=None):
        if figure is fig:crops.append(bbox.frozen())
        return adjust(figure,bbox,renderer,fixed_dpi)
    tight_bbox.adjust_bbox=capture_crop
    try:baseline=render()
    finally:tight_bbox.adjust_bbox=adjust
    fig.set_layout_engine(None)
    if crops:
        kwargs['bbox_inches']=crops[-1]
        kwargs['pad_inches']=0
    if not np.array_equal(render(),baseline):
        raise ValueError('Saved canvas differs after freezing exact export crop')
    backgrounds = [fig.patch] + [ax.patch for ax in fig.axes]
    artists = [a for a in fig.findobj() if isinstance(a, (Text, Line2D, Collection, Patch, AxesImage))
               and not any(a is b for b in backgrounds)]
    artists = [a for a in artists if not isinstance(a, Text) or a.get_text()]
    if len(artists) > max_artists:
        raise ValueError(f'Audit renderer element cap exceeded: {len(artists)}')
    relevance = np.zeros(baseline.shape[:2],dtype=np.float32)
    elements=[]
    for index, artist in enumerate(artists):
        visible = artist.get_visible()
        alpha = artist.get_alpha()
        reason = None
        if not visible:
            reason = 'artist_hidden'
        elif alpha == 0:
            reason = 'alpha_zero'
        mask = np.zeros(relevance.shape, dtype=bool)
        if reason is None:
            try:
                artist.set_visible(False)
                removed=render()
            finally:
                artist.set_visible(visible)
            if removed.shape != baseline.shape:
                raise ValueError('Canvas/crop changed after hiding artist')
            mask=np.any(np.abs(baseline.astype(np.int16)-removed.astype(np.int16))>1,axis=-1)
            if not mask.any():
                reason='no_final_pixel_contribution'
        ys,xs=np.nonzero(mask)
        bbox=None if not len(xs) else [int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
        elements.append(dict(id=f'artist-{index}',gid=artist.get_gid(),tag=type(artist).__name__,
                             text=artist.get_text() if isinstance(artist,Text) else '',
                             bbox=bbox,reason=reason,visible=bool(mask.any()),visible_pixels=int(mask.sum())))
        relevance=np.maximum(relevance,mask)
    if not np.array_equal(render(),baseline):
        raise ValueError('Matplotlib rendering is not stable')
    return baseline,relevance,elements
