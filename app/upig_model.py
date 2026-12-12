# Source-derived U-PIG preprocessing and architecture.
# The Phase1/Phase2 code below is copied verbatim from the uploaded inference script.
# Do not modify dimensions, normalization, image preprocessing, or threshold logic.
from __future__ import annotations
import io
import ipaddress
import json
import re
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image, ImageOps, ImageFile
from bs4 import BeautifulSoup
import tldextract
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = 210_000_000
EXT = tldextract.TLDExtract(suffix_list_urls=None)
IMAGE_FEATURE_DIM = 256
IMAGE_SIZE = 224
HOST_MAX = 96
PATH_MAX = 192
HTML_BYTE_MAX = 1536
URL_NUM_DIM = 28
HTML_STRUCT_DIM = 26
HIDDEN_DIM = 128
MODES = ("url", "url_html", "url_image", "full")

# Phase1 URL preprocessing (exact)
def normalize_url(url):
    if not isinstance(url,str):return ''
    url=url.strip()
    if not url:return ''
    if not re.match(r'^[A-Za-z][A-Za-z0-9+.-]*://',url):url='https://'+url
    try:
        p=urlsplit(url);host=(p.hostname or '').lower().rstrip('.')
        if not host:return ''
        port=p.port;scheme=(p.scheme or 'https').lower()
        netloc=('['+host+']' if ':' in host else host)
        if port and not (scheme=='http' and port==80) and not (scheme=='https' and port==443):netloc+=f':{port}'
        return urlunsplit((scheme,netloc,p.path or '/',p.query or '', ''))
    except (ValueError,AttributeError):return ''



# Phase1 URL feature extraction (exact)

EXT=tldextract.TLDExtract(suffix_list_urls=None)
SUSPICIOUS_WORDS=('login','signin','verify','secure','account','update','confirm','password','wallet',
                  'payment','support','auth','recover','bank','webscr','session','free','suspend','unlock')
URL_NUMERIC_NAMES=['len_url','len_host','len_path','len_query','num_dots','num_hyphens','num_at','num_percent',
                   'num_digits','num_equals','num_amp','num_qmark','num_slashes','num_subdomains',
                   'hostname_entropy','path_entropy','digit_ratio','special_ratio','host_is_ip',
                   'has_https','has_port','has_punycode','has_suspicious_word','num_suspicious_words',
                   'suspicious_tld','path_depth','num_query_params','has_encoded_chars']
SUSP_TLDS={'tk','ml','ga','cf','gq','top','xyz','click','work','support'}

def entropy(s):
    if not s:return 0.
    _,c=np.unique(list(s),return_counts=True);p=c/c.sum();return float(-(p*np.log2(p)).sum())

def url_parts(url):
    p=urlsplit(normalize_url(url));host=p.hostname or ''
    path=(p.path or '/')+('?' + p.query if p.query else '')
    return host,path

def url_numeric(url):
    url=normalize_url(url);p=urlsplit(url);host=p.hostname or '';path=p.path or '/';query=p.query or ''
    ext=EXT(host);digit=sum(c.isdigit() for c in url);special=sum(not c.isalnum() for c in url)
    try:ipaddress.ip_address(host);is_ip=1.
    except ValueError:is_ip=0.
    n_susp=sum(w in url.lower() for w in SUSPICIOUS_WORDS)
    values=[len(url),len(host),len(path),len(query),url.count('.'),url.count('-'),url.count('@'),url.count('%'),
            digit,url.count('='),url.count('&'),url.count('?'),url.count('/'),max(0,len(host.split('.'))-2),
            entropy(host),entropy(path+query),digit/max(len(url),1),special/max(len(url),1),is_ip,
            float(p.scheme=='https'),float(p.port is not None) if ':' not in host else 0.,
            float('xn--' in host),float(n_susp>0),n_susp,float(ext.suffix in SUSP_TLDS),
            len([x for x in path.split('/') if x]),len([x for x in query.split('&') if x]),float('%' in url)]
    assert len(values)==len(URL_NUMERIC_NAMES)
    # Compress heavy-tailed counts; proportions, entropy, booleans are already bounded.
    return np.asarray([np.log1p(max(0,v)) if i in range(14) or i in (23,25,26) else v
                       for i,v in enumerate(values)],dtype=np.float32)

def byte_encode(s,n):
    a=np.zeros((n,),dtype=np.int64);data=str(s).encode('utf-8','replace')
    if len(data)>n:
        keep=n//2;data=data[:keep]+data[-(n-keep):]
    for i,b in enumerate(data):a[i]=b+1
    return a
# Phase1 HTML preprocessor (exact)
HTML_KEYS=['log_html_size','n_forms','n_password_inputs','n_text_inputs','n_hidden_inputs',
           'n_email_inputs','n_tel_inputs','n_payment_inputs','n_iframes','n_scripts','n_external_scripts',
           'n_links','n_external_links','n_form_external','n_form_http','n_form_blank',
           'n_meta_refresh','n_obfuscated_js','n_fetch_calls','n_js_redirects','n_on_handlers',
           'n_hidden_elements','n_credential_words','has_post_form','has_cross_host_action','n_distinct_action_hosts']
HTML_LIMIT=80000
CREDENTIAL_WORDS=('password','credit card','cvv','verify account','sign in','log in','bank account','one-time password')
JS_OBF=('atob(','fromcharcode','eval(','unescape(','document.write(')
JS_REDIRECT=('location.href','location.replace','window.location','document.location')

def read_html_file(path):
    if not path:return ''
    try:
        with open(path,'r',encoding='utf-8',errors='replace') as f:return f.read(HTML_LIMIT)
    except (OSError,UnicodeError):return ''

def extract_html_features(html,url):
    if not html or not html.strip():return np.zeros(len(HTML_KEYS),dtype=np.float32),0
    soup=BeautifulSoup(html,'lxml')
    host=(urlsplit(normalize_url(url)).hostname or '').lower()
    reg=EXT(host);base=f'{reg.domain}.{reg.suffix}' if reg.suffix else host
    forms=soup.find_all('form',limit=100)
    inputs=soup.find_all('input',limit=500)
    scripts=soup.find_all('script',limit=200)
    iframes=soup.find_all('iframe',limit=100)
    links=soup.find_all('a',limit=500)
    ext_form=0;insecure=0;blank=0;actions=set();posts=0
    for form in forms:
        act=str(form.get('action') or '').strip();posts+=int(str(form.get('method') or '').lower()=='post')
        if not act:blank+=1;continue
        target=urlsplit(urljoin(normalize_url(url),act));ah=(target.hostname or '').lower()
        ar=EXT(ah);domain=(f'{ar.domain}.{ar.suffix}' if ar.suffix else ah)
        if ah:actions.add(domain)
        ext_form+=int(bool(ah) and domain!=base)
        insecure+=int(target.scheme=='http')
    external_links=0
    for a in links:
        href=str(a.get('href') or '')
        ah=(urlsplit(urljoin(normalize_url(url),href)).hostname or '').lower()
        ar=EXT(ah);domain=f'{ar.domain}.{ar.suffix}' if ar.suffix else ah
        external_links+=int(bool(ah) and domain!=base)
    source=' '.join(s.get_text(' ',strip=True)[:3000] for s in scripts)[:50000].lower()
    txt=soup.get_text(' ',strip=True)[:30000].lower()
    types=[str(x.get('type') or 'text').lower() for x in inputs]
    meta_refresh=sum(str(m.get('http-equiv','')).lower()=='refresh' for m in soup.find_all('meta',limit=100))
    handlers=sum(1 for t in soup.find_all(True,limit=2500) for k in t.attrs if str(k).lower().startswith('on'))
    hidden=sum('display:none' in str(t.get('style','')).replace(' ','').lower() for t in soup.find_all(True,limit=2500))
    data=[len(html),len(forms),types.count('password'),types.count('text'),types.count('hidden'),
          types.count('email'),types.count('tel'),sum(t in ('number','creditcard') for t in types),
          len(iframes),len(scripts),sum(bool(x.get('src')) for x in scripts),len(links),external_links,
          ext_form,insecure,blank,meta_refresh,sum(w in source for w in JS_OBF),
          source.count('fetch('),sum(w in source for w in JS_REDIRECT),handlers,hidden,
          sum(w in txt for w in CREDENTIAL_WORDS),int(posts>0),int(ext_form>0),len(actions)]
    assert len(data)==len(HTML_KEYS),(len(data),len(HTML_KEYS))
    return np.asarray([np.log1p(v) if i in (0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,25) else v
                       for i,v in enumerate(data)],dtype=np.float32),1


# Security-prioritized HTML text for a NEW trainable byte CNN. This is NOT M3/CodeBERT.
def compact_html_signal(html):
    if not html:return ''
    soup=BeautifulSoup(html,'lxml')
    parts=[]
    if soup.title:parts.append('TITLE '+soup.title.get_text(' ',strip=True)[:256])
    for tag in soup.find_all('form',limit=24):
        parts.append('FORM method='+str(tag.get('method') or '')+' action='+str(tag.get('action') or '')[:256])
    for tag in soup.find_all('input',limit=96):
        parts.append('INPUT '+' '.join(str(tag.get(k) or '')[:80] for k in ('type','name','id','placeholder','autocomplete')))
    for tag in soup.find_all('meta',limit=30):
        parts.append('META '+str(tag.get('http-equiv') or '')+' '+str(tag.get('content') or '')[:160])
    for tag in soup.find_all('iframe',limit=24):
        parts.append('IFRAME '+str(tag.get('src') or '')[:256])
    for tag in soup.find_all('script',limit=32):
        parts.append('SCRIPT '+str(tag.get('src') or '')[:160]+' '+tag.get_text(' ',strip=True)[:400])
    for tag in soup.find_all('a',limit=32):
        parts.append('LINK '+str(tag.get('href') or '')[:256])
    parts.append('BODY '+soup.get_text(' ',strip=True)[:1024])
    return '\n'.join(parts)



# Source: Phase2 Notebook cell 9 (URL, HTML and typed graph)
# Typed URL/HTML Graph architecture is copied IDENTICALLY from Phase1 for strict state load.
class ByteURLBranch(nn.Module):
    def __init__(self,d=128,max_position=192):
        super().__init__()
        self.emb=nn.Embedding(257,48,padding_idx=0)
        self.pos=nn.Embedding(max_position,48)
        self.conv=nn.Sequential(nn.Conv1d(48,d,5,padding=2,stride=2),nn.GELU(),nn.Dropout(.1))
        layer=nn.TransformerEncoderLayer(d_model=d,nhead=4,dim_feedforward=256,dropout=.12,batch_first=True,activation='gelu')
        self.transformer=nn.TransformerEncoder(layer,num_layers=2,enable_nested_tensor=False)
        self.score=nn.Linear(d,1)
    def forward(self,ids):
        b,l=ids.shape
        mask=ids.ne(0)
        x=self.emb(ids)+self.pos(torch.arange(l,device=ids.device)).unsqueeze(0)*mask.unsqueeze(-1)
        x=self.conv(x.transpose(1,2)).transpose(1,2)
        # Conv stride 2: any non-padding byte in the receptive field => valid position
        down=F.max_pool1d(mask.float().unsqueeze(1),kernel_size=5,padding=2,stride=2).squeeze(1)>0
        x=self.transformer(x,src_key_padding_mask=~down)
        logits=self.score(x).squeeze(-1).masked_fill(~down,-1e4)
        weight=torch.softmax(logits,dim=1)
        return (x*weight.unsqueeze(-1)).sum(1)

class RelGraphLayer(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.relation=nn.ModuleList([nn.Linear(d,d,bias=False) for _ in range(4)])
        self.self_layer=nn.Linear(d,d)
        self.norm=nn.LayerNorm(d)
        self.dropout=nn.Dropout(.12)
    def forward(self,h,mask,host_form_mismatch):
        # relation 0: URL HOST <-> PATH ; 1: HOST <-> HTML ; 2: HOST <-> IMAGE ; 3: HTML <-> IMAGE
        rels=[(0,1,0),(1,0,0),(0,2,1),(2,0,1),(0,3,2),(3,0,2),(2,3,3),(3,2,3)]
        outs=[self.self_layer(h[:,k]) for k in range(4)]
        counts=[torch.ones_like(mask[:,0:1]) for _ in range(4)]
        for dst,src,r in rels:
            ok=(mask[:,dst:dst+1]*mask[:,src:src+1])
            strength=(1.+.35*host_form_mismatch) if r==1 else 1.
            msg=self.relation[r](h[:,src])*ok*strength
            outs[dst]=outs[dst]+msg
            counts[dst]=counts[dst]+ok
        out=torch.stack([outs[k]/counts[k].clamp_min(1.) for k in range(4)],dim=1)
        out=self.norm(h+self.dropout(F.gelu(out)))
        return out*mask.unsqueeze(-1)

class HTMLByteEncoder(nn.Module):
    # New trainable encoder, NOT CodeBERT/old M3. Runtime-friendly on Kaggle T4.
    def __init__(self,d=128):
        super().__init__()
        self.embedding=nn.Embedding(257,32,padding_idx=0)
        self.cnn=nn.Sequential(
            nn.Conv1d(32,64,kernel_size=7,stride=2,padding=3),nn.GELU(),
            nn.Conv1d(64,d,kernel_size=5,stride=2,padding=2),nn.GELU(),
            nn.Conv1d(d,d,kernel_size=3,padding=1),nn.GELU())
        self.proj=nn.Sequential(nn.Linear(2*d,d),nn.LayerNorm(d))
    def forward(self,ids):
        x=self.embedding(ids).transpose(1,2)
        x=self.cnn(x)
        mask=F.max_pool1d(ids.ne(0).float().unsqueeze(1),kernel_size=7,stride=2,padding=3)
        mask=F.max_pool1d(mask,kernel_size=5,stride=2,padding=2)>0
        x=x*mask
        m=x.sum(dim=2)/mask.sum(dim=2).clamp_min(1.)
        z=x.masked_fill(~mask,-1e4).amax(dim=2)
        z=torch.where(mask.any(dim=2),z,torch.zeros_like(z))
        return self.proj(torch.cat([m,z],dim=-1))

class UPIG(nn.Module):
    def __init__(self,html_d,image_d,d=128):
        super().__init__()
        self.byte=ByteURLBranch(d)
        self.num_proj=nn.Sequential(nn.Linear(len(URL_NUMERIC_NAMES),d),nn.GELU(),nn.LayerNorm(d))
        self.html_byte=HTMLByteEncoder(d)
        self.html_proj=nn.Sequential(nn.Linear(html_d+d,d),nn.GELU(),nn.Linear(d,d),nn.LayerNorm(d))
        self.image_proj=nn.Sequential(nn.Linear(image_d,d),nn.GELU(),nn.Linear(d,d),nn.LayerNorm(d))
        self.node_kind=nn.Parameter(torch.zeros(4,d))
        self.graph=nn.ModuleList([RelGraphLayer(d) for _ in range(2)])
        self.readout=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Dropout(.25),nn.Linear(d,1))
    def encode_base(self,b):
        host=self.byte(b['host'])+self.num_proj(b['num'])
        path=self.byte(b['path'])
        html=self.html_proj(torch.cat([b['html_struct'],self.html_byte(b['html_bytes'])],dim=-1))
        image=self.image_proj(b['image_feat'])
        return torch.stack([host,path,html,image],dim=1)+self.node_kind.unsqueeze(0)
    def predict_from_encoded(self,encoded,b,allow_html=True,allow_image=True):
        bs=encoded.shape[0];device=encoded.device
        if isinstance(allow_html,bool):allow_html=torch.full((bs,),float(allow_html),device=device)
        if isinstance(allow_image,bool):allow_image=torch.full((bs,),float(allow_image),device=device)
        hflag=b['has_html']*allow_html.float()
        iflag=b['has_image']*allow_image.float()
        mask=torch.stack([torch.ones_like(hflag),torch.ones_like(hflag),hflag,iflag],dim=1)
        h=encoded*mask.unsqueeze(-1)
        mismatch=b['edge_mismatch'].float().clamp(0,1).unsqueeze(1)
        for layer in self.graph:h=layer(h,mask,mismatch)
        pooled=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1.)
        return self.readout(torch.cat([h[:,0],pooled],dim=-1)).squeeze(1)
    def forward(self,b,allow_html=True,allow_image=True):
        return self.predict_from_encoded(self.encode_base(b),b,allow_html,allow_image)

# Source: Phase2 Notebook cell 10 (custom visual CNN)
# CUSTOM VISUAL CNN viết từ torch.nn layers: cảm hứng MobileNetV3 nhưng KHÔNG copy kiến trúc/model.
# Primitive definitions: depthwise, pointwise, inverted bottleneck, SE, hard nonlinearities.
class HardSigmoid(nn.Module):
    def forward(self,x):return F.relu6(x+3.,inplace=False)/6.

class HardSwish(nn.Module):
    def forward(self,x):return x*(F.relu6(x+3.,inplace=False)/6.)

def make_divisible(v,divisor=8):
    return max(divisor,int((v+divisor/2)//divisor*divisor))

class ConvNormAct(nn.Sequential):
    def __init__(self,in_ch,out_ch,kernel=3,stride=1,groups=1,act='hs'):
        a=HardSwish() if act=='hs' else nn.ReLU(inplace=True) if act=='relu' else nn.Identity()
        super().__init__(nn.Conv2d(in_ch,out_ch,kernel,stride,padding=kernel//2,groups=groups,bias=False),
                         nn.BatchNorm2d(out_ch),a)

class SqueezeExcite(nn.Module):
    def __init__(self,ch,reduction=4):
        super().__init__();reduced=make_divisible(ch//reduction,8)
        self.reduce=nn.Conv2d(ch,reduced,1)
        self.expand=nn.Conv2d(reduced,ch,1)
        self.gate=HardSigmoid()
    def forward(self,x):
        scale=F.adaptive_avg_pool2d(x,1)
        scale=F.relu(self.reduce(scale),inplace=True)
        return x*self.gate(self.expand(scale))

class InvertedResidualBlock(nn.Module):
    def __init__(self,in_ch,out_ch,kernel,stride,expand,se,act):
        super().__init__()
        hidden=make_divisible(in_ch*expand,8)
        self.use_skip=(stride==1 and in_ch==out_ch)
        components=[]
        if hidden!=in_ch:components.append(ConvNormAct(in_ch,hidden,kernel=1,act=act))
        components.append(ConvNormAct(hidden,hidden,kernel=kernel,stride=stride,groups=hidden,act=act))
        if se:components.append(SqueezeExcite(hidden))
        components.append(ConvNormAct(hidden,out_ch,kernel=1,act='none'))
        self.layers=nn.Sequential(*components)
    def forward(self,x):
        out=self.layers(x)
        return x+out if self.use_skip else out

class CustomPhishingVisualCNN(nn.Module):
    """Self-built screenshot encoder, not the torchvision MobileNetV3 architecture/weights.
    Custom channel stages: 16->24->32->48->72->96, adapted to webpage layout.
    """
    def __init__(self,output_dim=256):
        super().__init__()
        self.stem=ConvNormAct(3,16,kernel=3,stride=2,act='hs')
        # Each tuple (out_channels, kernel, stride, expansion, use_SE, activation)
        stages=[
          (16,3,1,2,True,'relu'),
          (24,3,2,3,False,'relu'),(24,3,1,3,False,'relu'),
          (32,5,2,3,True,'relu'),(32,5,1,3,True,'hs'),
          (48,5,2,4,True,'hs'),(48,5,1,4,True,'hs'),
          (72,5,2,4,True,'hs'),(72,5,1,4,True,'hs'),
          (96,5,1,4,True,'hs'),(96,5,1,4,True,'hs')]
        blocks=[];channels=16
        for output,k,s,e,with_se,act in stages:
            blocks.append(InvertedResidualBlock(channels,output,k,s,e,with_se,act));channels=output
        self.blocks=nn.Sequential(*blocks)
        self.final_conv=ConvNormAct(channels,192,kernel=1,stride=1,act='hs')
        self.proj=nn.Sequential(nn.Linear(192,output_dim),nn.LayerNorm(output_dim),HardSwish())
    def forward(self,images):
        x=self.stem(images)
        x=self.blocks(x)
        x=self.final_conv(x)
        x=F.adaptive_avg_pool2d(x,1).flatten(1)
        return self.proj(x)

class UPIGStage2(UPIG):
    def __init__(self,html_d,image_d,d=128):
        super().__init__(html_d,image_d,d)
        self.image_backbone=CustomPhishingVisualCNN(output_dim=image_d)
        self.image_aux=nn.Linear(image_d,1)
        self.visual_pretrained=False

    def encode_with_image(self,b,include_image=True):
        n=len(b['host']);device=b['host'].device
        features=torch.zeros(n,IMAGE_FEATURE_DIM,device=device,dtype=torch.float32)
        if include_image:
            valid=torch.nonzero(b['has_image']>.5,as_tuple=False).view(-1)
            if valid.numel()>0:
                # No CNN forward on CAO70K/other missing-image rows.
                image_features=self.image_backbone(b['image_tensor'].index_select(0,valid))
                features=features.index_copy(0,valid,image_features)
        data=dict(b);data['image_feat']=features
        return super().encode_base(data),features

    def forward(self,b,allow_html=True,allow_image=True):
        encoded,_=self.encode_with_image(b,include_image=bool(allow_image))
        return self.predict_from_encoded(encoded,b,allow_html,allow_image)



class UPIGDetector:
    """Inference wrapper for the 8-epoch Custom-CNN Phase2 checkpoints."""

    def __init__(self, models_dir: Path, device: torch.device = DEVICE):
        self.device = torch.device(device)
        models_dir = Path(models_dir)
        p1_path = models_dir / "upig_phase1_best.pt"
        p2_path = models_dir / "upig_phase2_best.pt"
        thresholds_path = models_dir / "decision_thresholds_from_val.json"
        for path in (p1_path,p2_path,thresholds_path):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing {path}. Use outputs from Kaggle notebooks "
                    "thietkecnnphase1 and thietkecnnphase2. "
                    "Do not rename old MobileNet Resume checkpoints."
                )
        # The training checkpoints contain NumPy arrays, so weights_only=False is
        # necessary on these files. LOAD ONLY files generated by your own training.
        p1 = torch.load(p1_path, map_location="cpu", weights_only=False)
        p2 = torch.load(p2_path, map_location="cpu", weights_only=False)
        if p1.get("architecture_version") != "upig-v3-custom-cnn":
            raise ValueError("Phase 1 is NOT the custom-CNN U-PIG v3 checkpoint")
        if p2.get("architecture") != "upig-v3-custom-mobile-style-cnn-scratch":
            raise ValueError("Phase 2 is NOT the custom visual CNN checkpoint")
        if p2.get("visual_pretrained") is not False:
            raise ValueError("Expected a scratch-trained custom CNN")
        if p2.get("image_size") != IMAGE_SIZE:
            raise ValueError("Checkpoint has a different screenshot size")
        if p2.get("phase1_signatures") != p1.get("manifest_signatures"):
            raise ValueError("Phase 1/2 checkpoints belong to different experiments")
        if p2.get("phase1_best_epoch") != p1.get("epoch"):
            raise ValueError("Phase 1 best epoch does not match Phase 2 handoff")
        hparams = p1["hparams"]
        dims = dict(hidden_dim=HIDDEN_DIM,host_max=HOST_MAX,path_max=PATH_MAX,
                    html_byte_max=HTML_BYTE_MAX,image_dim=IMAGE_FEATURE_DIM,
                    html_dim=HTML_STRUCT_DIM)
        for key, expected in dims.items():
            if int(hparams.get(key, -1)) != expected:
                raise ValueError(f"Mismatch {key}: expected {expected}, found {hparams.get(key)}")
            if int(p2["hparams"].get(key, -1)) != expected:
                raise ValueError(f"Mismatch {key} in Phase 2 hparams")
        self.url_mean = np.asarray(p1["url_scaler_mean"], dtype=np.float32)
        self.url_scale = np.asarray(p1["url_scaler_scale"], dtype=np.float32)
        self.html_mean = np.asarray(p1["html_scaler_mean"], dtype=np.float32)
        self.html_scale = np.asarray(p1["html_scaler_scale"], dtype=np.float32)
        if (self.url_mean.shape != (URL_NUM_DIM,) or self.url_scale.shape != (URL_NUM_DIM,)
                or self.html_mean.shape != (HTML_STRUCT_DIM,)
                or self.html_scale.shape != (HTML_STRUCT_DIM,)):
            raise ValueError("Scaler feature dimension mismatch")
        if (np.any(self.url_scale <= 0) or np.any(self.html_scale <= 0)
                or not np.isfinite(self.url_mean).all() or not np.isfinite(self.html_mean).all()
                or not np.isfinite(self.url_scale).all() or not np.isfinite(self.html_scale).all()):
            raise ValueError("Invalid Phase 1 train-only scalers")
        self.thresholds = json.loads(thresholds_path.read_text(encoding="utf-8-sig"))
        for mode in MODES:
            th = self.thresholds.get(mode)
            if not isinstance(th, (int, float)) or not (0 < float(th) < 1):
                raise ValueError(f"Invalid validation threshold for {mode}: {th}")
            self.thresholds[mode] = float(th)
        self.model = UPIGStage2(HTML_STRUCT_DIM, IMAGE_FEATURE_DIM, HIDDEN_DIM)
        # strict=True ensures no old MobileNet weights slip into the new model.
        self.model.load_state_dict(p2["state_dict"],strict=True)
        self.model.to(self.device).eval()
        self.epoch = int(p2["epoch"])
        self.model_version = p2["architecture"]
        print(f"U-PIG CUSTOM CNN LOADED | best epoch={self.epoch} | device={self.device}")
        print("Decision thresholds:", self.thresholds)

    def prepare_input(self, url: str, html: str | None, screenshot: Path | None):
        norm = normalize_url(url)
        if not norm:
            raise ValueError(f"Invalid input URL: {url!r}")
        host, path = url_parts(norm)
        num = (url_numeric(norm) - self.url_mean) / self.url_scale
        has_html = bool(html and html.strip())
        if has_html:
            html = html[:HTML_LIMIT]
            features, available = extract_html_features(html, norm)
            has_html = bool(available)
            html_num = (features-self.html_mean)/self.html_scale
            html_bytes = byte_encode(compact_html_signal(html),HTML_BYTE_MAX)
            edge_mismatch = float(features[HTML_KEYS.index("has_cross_host_action")] > 0)
        else:
            html_num = np.zeros(HTML_STRUCT_DIM,dtype=np.float32)
            html_bytes = np.zeros(HTML_BYTE_MAX,dtype=np.int64)
            edge_mismatch = 0.

        image = torch.zeros(3,IMAGE_SIZE,IMAGE_SIZE,dtype=torch.float32)
        has_image = bool(screenshot and Path(screenshot).is_file())
        if has_image:
            # IDENTICAL to Phase2 cell4/5: letterbox on white, JPEG quality 85,
            # then divide by 255 and normalize by training ImageNet stats.
            with Image.open(screenshot) as im:
                im=ImageOps.pad(im.convert('RGB'),(IMAGE_SIZE,IMAGE_SIZE),
                    method=Image.Resampling.BILINEAR,color=(255,255,255))
                mem=io.BytesIO()
                im.save(mem,'JPEG',quality=85,optimize=False)
            mem.seek(0)
            with Image.open(mem) as im:
                pixels=np.asarray(im.convert('RGB'),dtype=np.float32)/255.
            mean=np.asarray([.485,.456,.406],dtype=np.float32)
            std=np.asarray([.229,.224,.225],dtype=np.float32)
            image=torch.from_numpy(((pixels-mean)/std).transpose(2,0,1).copy())
        batch=dict(
            host=torch.from_numpy(byte_encode(host,HOST_MAX)[None]).long().to(self.device),
            path=torch.from_numpy(byte_encode(path,PATH_MAX)[None]).long().to(self.device),
            num=torch.from_numpy(num[None].astype(np.float32)).to(self.device),
            html_bytes=torch.from_numpy(html_bytes[None]).long().to(self.device),
            html_struct=torch.from_numpy(html_num[None].astype(np.float32)).to(self.device),
            image_tensor=image.unsqueeze(0).to(self.device),
            image_feat=torch.zeros(1,IMAGE_FEATURE_DIM,dtype=torch.float32,device=self.device),
            has_html=torch.tensor([float(has_html)],dtype=torch.float32,device=self.device),
            has_image=torch.tensor([float(has_image)],dtype=torch.float32,device=self.device),
            edge_mismatch=torch.tensor([edge_mismatch],dtype=torch.float32,device=self.device),
        )
        return batch,has_html,has_image

    @torch.inference_mode()
    def predict(self, url: str, html: str | None, screenshot: Path | None):
        batch,has_html,has_image=self.prepare_input(url,html,screenshot)
        mode="full" if has_html and has_image else (
            "url_html" if has_html else ("url_image" if has_image else "url"))
        with torch.autocast('cuda',dtype=torch.float16,enabled=self.device.type=='cuda'):
            logits=self.model(batch,allow_html=has_html,allow_image=has_image)
        prob=float(torch.sigmoid(logits.float())[0].item())
        if not np.isfinite(prob) or not 0 <= prob <= 1:
            raise RuntimeError("Invalid probability from U-PIG")
        return dict(mode=mode,phishing_probability=prob,threshold=self.thresholds[mode],
                    prediction="PHISHING" if prob >= self.thresholds[mode] else "BENIGN")


# Capture-validation helpers from source (network fetch is in safe_crawler.py).
import hashlib
import time
CAPTURE_BLOCKED = {'HTTP_403_BLOCKED', 'HTTP_429_BLOCKED', 'BOT_CHALLENGE'}
BOT_MARKERS = (
    'verify you are human', 'verify that you are human',
    'checking your browser', 'just a moment', 'robot check',
    'press & hold', 'unusual traffic', 'you have been blocked',
    'cloudflare ray id', 'captcha challenge', 'complete the captcha',
    'please complete the security verification',
    'please enable javascript and cookies to continue',
)
PAGE_ERROR_MARKERS = (
    "this site can't be reached", "this page isn't working",
    'err_name_not_resolved', 'err_connection_refused',
    '502 bad gateway', '503 service unavailable', '504 gateway timeout',
)
# ROBUST PUBLIC-PAGE CAPTURE: HTML AND SCREENSHOT ARE INDEPENDENT
# ============================================================
import requests
from playwright.sync_api import TimeoutError as PlaywrightTimeout


# Crawl logic adapted from the supplied CrossPhire notebook. Model preprocessing
# is deliberately unchanged: M3 and M4 have their own training contracts.
import hashlib
from urllib.parse import urljoin

PAGE_MIN_WAIT_MS = 3500
PAGE_STABLE_CHECK_MS = 1250
PAGE_STABLE_ROUNDS = 2
PAGE_MAX_WAIT_MS = 14000
CRAWL_USER_AGENT = (
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
    'AppleWebKit/537.36 (KHTML, like Gecko) '
    'Chrome/152.0.0.0 Safari/537.36'
)


def url_candidates(url):
    """Preserve URL identity. Do not rewrite host, scheme or query for testing."""
    return [normalize_input_url(url)]


def normalize_input_url(url):
    url = str(url).strip()
    if not re.match(r'^https?://', url, re.I):
        url = 'https://' + url
    return url


def page_quality(html, visible='', title=''):
    soup = BeautifulSoup(html or '', 'lxml')
    body = soup.body or soup
    for node in body.find_all(['script', 'style', 'noscript', 'template']):
        node.decompose()
    body_text = ' '.join(body.stripped_strings)[:12000]
    text = (visible or '').strip() or body_text
    lead = (title + '\n' + text[:2500] + '\n' + body_text[:1000]).lower()
    if any(marker in lead for marker in BOT_MARKERS):
        return False, 'BOT_CHALLENGE', len(text)
    if any(marker in lead[:500] for marker in PAGE_ERROR_MARKERS):
        return False, 'ERROR_PAGE', len(text)
    if not html or len(html) < 100:
        return False, 'EMPTY_HTML', len(text)
    if len(text) < 35 and not (soup.find('form') and soup.find('input')):
        return False, 'EMPTY_OR_JS_SHELL', len(text)
    return True, 'HTML_VALID', len(text)


def screenshot_quality(path):
    from PIL import Image
    with Image.open(path) as im:
        im.thumbnail((256, 256))
        arr = np.asarray(im.convert('RGB'), dtype=np.float32)
    white = float(np.mean(np.all(arr >= 248, axis=2)))
    black = float(np.mean(np.all(arr <= 7, axis=2)))
    stdev = float(arr.std())
    if white >= 0.99:
        return False, 'BLANK_WHITE', dict(white=white, black=black, std=stdev)
    if black >= 0.99:
        return False, 'BLANK_BLACK', dict(white=white, black=black, std=stdev)
    if stdev < 3.0:
        return False, 'BLANK_FLAT', dict(white=white, black=black, std=stdev)
    return True, 'IMAGE_VALID', dict(white=white, black=black, std=stdev)


def page_signature(page):
    try:
        title = page.title() or ''
        body = page.locator('body').inner_text(timeout=3000)
        normalized = re.sub(r'\s+', ' ', body).strip()
        sig = (page.url, title, hashlib.sha256(normalized.encode()).hexdigest(), len(normalized))
        return sig, body
    except Exception:
        return (page.url, '', '', 0), ''


def wait_until_stable(page):
    page.wait_for_timeout(PAGE_MIN_WAIT_MS)
    last = None
    stable = 0
    elapsed = PAGE_MIN_WAIT_MS
    body = ''
    while elapsed < PAGE_MAX_WAIT_MS:
        sig, body = page_signature(page)
        title = sig[1].strip().lower()
        low = body.strip().lower()
        loading = (len(body.strip()) < 60 or title in ('loading', 'loading...', 'please wait')
                   or low in ('loading', 'loading...', 'please wait'))
        stable = stable + 1 if sig == last and not loading else 0
        if stable >= PAGE_STABLE_ROUNDS:
            return elapsed, True, body
        last = sig
        step = min(PAGE_STABLE_CHECK_MS, PAGE_MAX_WAIT_MS - elapsed)
        page.wait_for_timeout(step)
        elapsed += step
    return elapsed, False, body



def same_page(u1, u2):
    if not u1 or not u2:
        return False
    a, b = urlsplit(u1), urlsplit(u2)
    return (a.scheme.lower() == b.scheme.lower() and
            (a.hostname or "").lower() == (b.hostname or "").lower() and
            (a.path or "/") == (b.path or "/") and a.query == b.query)


def status_from_attempts(attempts, kind):
    if not attempts:
        return "NOT_CAPTURED"
    statuses = [rec.get("html_status" if kind == "html" else "screenshot_status")
                for rec in attempts if rec]
    # Do not lose a real 404/403 signal because another attempt timed out.
    for status in statuses:
        if status and (status.startswith("HTTP_") or status in ("BOT_CHALLENGE", "ERROR_PAGE")):
            return status
    return statuses[-1] if statuses else "NOT_CAPTURED"


