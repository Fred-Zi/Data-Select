"""Compare recovery decoder to PyArrow's own writer on real page bytes."""
import tempfile
import unittest
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from parquet_pages import page_header,decode_page


class PageRecovery(unittest.TestCase):
    def test_plain_and_dictionary_page_recovery(self):
        for use_dictionary in (False,True):
            values=[b'image-'+str(i%113).encode()+b'\x00\xff'*23 for i in range(2500)]
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'pages.parquet'
                pq.write_table(pa.table({'image':values}),path,compression='snappy',
                               use_dictionary=use_dictionary,data_page_size=1024,write_batch_size=128)
                q=pq.ParquetFile(path);column=q.metadata.row_group(0).column(0);raw=path.read_bytes()
                offset=column.dictionary_page_offset if column.has_dictionary_page else column.data_page_offset
                dictionary=None;got=[]
                while len(got)<len(values):
                    header,size=page_header(raw[offset:offset+4096]);offset+=size
                    data=raw[offset:offset+header[3]];offset+=header[3]
                    decoded=decode_page(header,data,dictionary)
                    if header[1]==2:dictionary=decoded
                    else:got.extend(decoded)
                self.assertEqual(got,values)


if __name__=='__main__':unittest.main()
