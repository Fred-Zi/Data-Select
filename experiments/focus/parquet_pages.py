"""Small strict Parquet V1 BYTE_ARRAY page decoder for source-shard recovery.

This avoids downloading a 13GB row group for a 9K-row repair. Unsupported page
layouts fail explicitly. Production dataset loading continues to use PyArrow.
"""
import struct


class Compact:
    def __init__(self,data):self.data=memoryview(data);self.pos=0
    def byte(self):
        value=self.data[self.pos];self.pos+=1;return value
    def varint(self):
        value=shift=0
        while True:
            b=self.byte();value|=(b&127)<<shift
            if not b&128:return value
            shift+=7
            if shift>64:raise ValueError('Invalid compact integer')
    def integer(self):
        n=self.varint();return (n>>1)^-(n&1)
    def value(self,kind):
        if kind in (1,2):return kind==1
        if kind==3:return self.byte()
        if kind in (4,5,6):return self.integer()
        if kind==7:
            value=struct.unpack_from('<d',self.data,self.pos)[0];self.pos+=8;return value
        if kind==8:
            n=self.varint();value=bytes(self.data[self.pos:self.pos+n]);self.pos+=n;return value
        if kind in (9,10):
            b=self.byte();n=b>>4;subkind=b&15
            if n==15:n=self.varint()
            return [self.value(subkind) for _ in range(n)]
        if kind==11:
            n=self.varint()
            if not n:return []
            b=self.byte();return [(self.value(b>>4),self.value(b&15)) for _ in range(n)]
        if kind==12:return self.fields()
        raise ValueError('Unsupported compact type '+str(kind))
    def fields(self):
        result={};last=0
        while True:
            b=self.byte()
            if not b:return result
            kind=b&15;delta=b>>4;field=last+delta if delta else self.integer();last=field
            result[field]=self.value(kind)


def page_header(data):
    reader=Compact(data);fields=reader.fields()
    if fields.get(1) not in (0,1,2,3) or fields.get(3,-1)<0:raise ValueError('Invalid page header')
    return fields,reader.pos


def hybrid(data,width,count):
    reader=Compact(data);values=[]
    while len(values)<count:
        header=reader.varint()
        if header&1:
            n=(header>>1)*8;size=(n*width+7)//8
            raw=int.from_bytes(reader.data[reader.pos:reader.pos+size],'little');reader.pos+=size
            values.extend((raw>>(i*width))&((1<<width)-1) for i in range(n))
        else:
            n=header>>1;size=(width+7)//8
            value=int.from_bytes(reader.data[reader.pos:reader.pos+size],'little');reader.pos+=size
            if not n:raise ValueError('Zero-length RLE run')
            values.extend([value]*n)
    return values[:count]


def plain_bytes(data,count):
    values=[];position=0
    for _ in range(count):
        size=struct.unpack_from('<I',data,position)[0];position+=4
        if position+size>len(data):raise ValueError('Truncated byte array')
        values.append(bytes(data[position:position+size]));position+=size
    if position!=len(data):raise ValueError('Trailing bytes in plain page')
    return values


def decode_page(header,compressed,dictionary=None,nullable=True):
    import pyarrow as pa
    data=pa.Codec('snappy').decompress(compressed,header[2]).to_pybytes()
    if header[1]==2:
        if header[7][2]!=0:raise ValueError('Only PLAIN dictionary entries supported')
        return plain_bytes(data,header[7][1])
    if header[1]!=0:raise ValueError('Only V1 data pages supported')
    info=header[5];count=info[1];position=0
    if nullable:
        if info[3]!=3:raise ValueError('Only RLE definition levels supported')
        size=struct.unpack_from('<I',data)[0]
        if hybrid(data[4:4+size],1,count)!=[1]*count:raise ValueError('Source image nulls need separate handling')
        position=4+size
    payload=data[position:]
    if info[2]==0:return plain_bytes(payload,count)
    if info[2] in (2,8) and dictionary is not None:
        indices=hybrid(payload[1:],payload[0],count)
        return [dictionary[i] for i in indices]
    raise ValueError('Unsupported BYTE_ARRAY encoding '+str(info[2]))
