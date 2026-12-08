"""Regressions that previously broke input-region annotation."""
import unittest
import numpy as np
from audit import task_from_code
from source_mapping import reference_candidates
from visibility import raster_stability
from visibility_contract import contract


class ReferenceMapping(unittest.TestCase):
    def test_inline_svg_does_not_turn_page_into_svg(self):
        self.assertEqual(task_from_code('<html><body><svg><rect/></svg></body></html>'),'web')

    def test_edit_target_is_never_used_for_old_image(self):
        old='<!DOCTYPE html><html><body>OLD</body></html>'
        candidates=reference_candidates(dict(source_task='web_edit',
            prompt='Instructions mention ```html and ```.\nCode:\n'+old+'\nThe webpage screenshot:\n',
            code='```html\n<html>NEW_TARGET</html>\n```'))
        self.assertEqual(len(candidates),1)
        self.assertEqual(candidates[0]['code'],old)
        self.assertEqual(candidates[0]['provenance'],'input_code')

    def test_tiny_raster_jitter_does_not_hide_content_change(self):
        base=np.zeros((1000,1000,3),dtype=np.uint8)
        jitter=base.copy();jitter[0,0]=9
        self.assertTrue(raster_stability(base,jitter)['stable'])
        shifted=base.copy();shifted[20:40,20:40]=255
        self.assertFalse(raster_stability(base,shifted)['stable'])

    def test_blocked_canvas_is_not_certified_by_background_agreement(self):
        check=contract(dict(task='web',code='<html><canvas></canvas><script>drawChart()</script></html>',assets=[]))
        self.assertFalse(check['verified'])

    def test_missing_small_image_remains_unverified(self):
        self.assertFalse(contract(dict(task='web',code='<html><img src="rick.jpg"></html>',assets=[]))['verified'])

    def test_svg_animation_requires_a_verified_frame_contract(self):
        self.assertFalse(contract(dict(task='svg',code='<svg><rect><animate attributeName="x"/></rect></svg>'))['verified'])
        self.assertTrue(contract(dict(task='svg',code='<svg><rect width="10" height="10"/></svg>'))['verified'])

    def test_show_captured_before_figure_clear(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import io
        from PIL import Image
        from render_example import render_chart
        fig,ax=plt.subplots(figsize=(2,1),dpi=40)
        ax.plot([0,1],[0,1],color='red');buf=io.BytesIO();fig.savefig(buf,format='png')
        truth=np.asarray(Image.open(buf).convert('RGB'));plt.close('all')
        code="import matplotlib.pyplot as plt\nfig,ax=plt.subplots(figsize=(2,1),dpi=40)\nax.plot([0,1],[0,1],color='red')\nplt.show()\nplt.clf()"
        base,relevance,nodes=render_chart(code,truth)
        self.assertTrue(np.array_equal(base,truth))
        self.assertTrue(relevance.any())

    def test_tight_export_uses_original_savefig_crop(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import io
        from PIL import Image
        from chart_visibility import figure_visibility
        fig,ax=plt.subplots(figsize=(3.3,2.2))
        ax.plot([0,1],[0,1]);ax.set_title('Tight crop at export DPI');fig.tight_layout()
        options=dict(dpi=80,bbox_inches='tight',bbox_extra_artists=[ax.title])
        data=io.BytesIO();fig.savefig(data,format='png',**options)
        truth=np.asarray(Image.open(data).convert('RGB'))
        base,_,_=figure_visibility(fig,options)
        self.assertTrue(np.array_equal(base,truth))
        plt.close('all')


if __name__=='__main__':unittest.main()
