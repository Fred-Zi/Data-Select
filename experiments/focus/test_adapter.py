import io
import unittest
from PIL import Image
from adapter import canonical_prefill,image_placeholder_spans


def image_bytes():
    buffer=io.BytesIO();Image.new('RGB',(32,32),'blue').save(buffer,format='PNG')
    return buffer.getvalue()


class InputContract(unittest.TestCase):
    def test_final_answer_never_enters_prefill(self):
        row={'messages':[{'role':'system','content':'system'},
             {'role':'user','content':'First instruction <image> later instruction <image>'},
             {'role':'assistant','content':'SECRET_TARGET_CODE'}],
             'images':[{'bytes':image_bytes()},{'bytes':image_bytes()}]}
        conversation,images,answer=canonical_prefill(row,'janus')
        self.assertEqual(answer,'SECRET_TARGET_CODE')
        self.assertNotIn('SECRET_TARGET_CODE',str(conversation))
        self.assertEqual(len(images),2)
        self.assertEqual([p['type'] for p in conversation[-1]['content']],['text','image','text','image'])

    def test_text_only_remains_valid(self):
        row={'messages':[{'role':'user','content':'Make a chart'},
                         {'role':'assistant','content':'chart code'}],'images':[]}
        _,images,answer=canonical_prefill(row,'janus')
        self.assertEqual(images,[])
        self.assertEqual(answer,'chart code')

    def test_ambiguous_image_role_requires_audit(self):
        row={'messages':[{'role':'user','content':'Make a chart'},
                         {'role':'assistant','content':'chart code'}],
             'images':[{'bytes':image_bytes()}]}
        with self.assertRaises(ValueError):canonical_prefill(row,'janus')

    def test_svg_tag_literals_remain_text_without_images(self):
        text='Use an SVG `<image>` element.\n```svg\n<image>\n```'
        row={'messages':[dict(role='user',content=text),dict(role='assistant',content='answer')],'images':[]}
        conversation,images,_=canonical_prefill(row,'janus')
        self.assertEqual(images,[])
        self.assertEqual(conversation[0]['content'],[dict(type='text',text=text)])

    def test_native_image_prefix_preserves_inline_svg_tags(self):
        text='<image>\nUse an SVG `<image>` or a <path>.'
        row={'messages':[dict(role='user',content=text),dict(role='assistant',content='answer')],
             'images':[dict(bytes=image_bytes())]}
        conversation,images,_=canonical_prefill(row,'janus')
        self.assertEqual(len(images),1)
        self.assertEqual(conversation[0]['content'][1]['text'],'\nUse an SVG `<image>` or a <path>.')

    def test_surplus_standalone_markers_are_not_guessed(self):
        messages=[dict(role='user',content='<image>\nDescription\n<image>\n')]
        with self.assertRaises(ValueError):image_placeholder_spans(messages,1)

    def test_multiple_native_prefixes_preserve_literal_tags(self):
        messages=[dict(role='user',content='<image>\n<image>\nDraw `<image>`.')]
        self.assertEqual(image_placeholder_spans(messages,2),[[(0,7),(8,15)]])


if __name__=='__main__':unittest.main()
