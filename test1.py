#!/usr/bin/env python3
# coding: utf-8
"""U-PIG 40-URL real-web inference with Playwright + requests fallback.

Uses the INDEPENDENT U-PIG network (NOT legacy M1-M5 late fusion):
    URL Byte Transformer + numeric features
    HTML Byte-CNN + security features
    MobileNetV3-Small screenshot encoder (224x224, trained 4+ epochs)
    Typed relational graph and one phishing classifier.

Needed under models/ (trusted files you trained yourself):
    upig_phase2_resume_best.pt    from resume output / models
    upig_phase1_best.pt           from Phase1 output / models (SCALER stats)
    decision_thresholds_val.json  from resume output

Install:
    pip install torch torchvision numpy pillow beautifulsoup4 lxml tldextract requests playwright
    python -m playwright install chromium

Usage:
    python test_40_urls_upig.py
    python test_40_urls_upig.py --only 1,21,23
    python test_40_urls_upig.py --resume
    python test_40_urls_upig.py --crawl-only

Never open live phishing sites on a browser with personal credentials/cookies.
This script uses a fresh browser context and DOES NOT interact with page forms.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import ipaddress
import json
import re
import time
import traceback
from collections import Counter
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import numpy as np
import requests
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small
from torchvision import transforms
from PIL import Image, ImageOps, ImageFile
from bs4 import BeautifulSoup
import tldextract
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeout

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
DEFAULT_OUT = ROOT / "result_40_urls_upig"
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


# -------------------------------------------------------------
# 40 URLs copied exactly from the original supplied late-fusion script
# -------------------------------------------------------------
# TEST_URLS = [
#     # 1-20: labeled BENIGN in the supplied test list
#     'https://mass.gov/',
#     'https://eduskunta.fi/',
#     'https://liebherr.com/',
#     'https://upi.com/',
#     'https://edupage.org/',
#     'https://geeksforgeeks.org/',
#     'https://what3words.com/',
#     'https://schneier.com/',
#     'https://drift.com/',
#     'https://typeform.com/',
#     'https://webofscience.com/',
#     'https://znews.vn/',
#     'https://qwen.ai/',
#     'https://indeed.com/',
#     'https://gdt.gov.vn/',
#     'https://matterport.com/',
#     'https://bfi.org.uk/',
#     'https://home.cern/',
#     'https://bocongan.gov.vn/',
#     'https://perplexity.ai/',
#     # 21-40: labeled PHISHING in the supplied test list
#     'https://www.roblox.com.et/users/7280036217/profile',
#     'https://s4w.in/recwU',
#     'https://www.roblox.com.et/users/2977314015/profile',
#     'https://s4w.in/gHboQ',
#     'https://www.robiox.com.gr/users/8070655915/profile',
#     'https://yukoncloud.cloud/Adobe_Installer.html',
#     'https://compositura.com/js/indexe.html#lawrence',
#     'https://robloxr.com.es/users/775450188/profile',
#     'https://steomcomnmunity.ru/765678242749772',
#     'https://is.gd/steamcommunity765678242749772',
#     'http://app.shopledgerapp.com/',
#     'http://wquie-eiiow201113.pages.dev/help/contact/292730103411180appeals/submit-appeal-form/return',
#     'https://platform-policy-help-phi.vercel.app/required.html/',
#     'https://qr-codes.io/j8aWFr',
#     'http://www.coastalrealtyconnections.com/wp-content/uploads/2026/10/bible-readings-1.html#lorixpro@532a50b8bfb6dfe5bd534e5def05c5e17816.com',
#     'https://www.roblox.com.et/users/643208279/profile',
#     'https://s4w.in/www-roblox-com-users-64208279-profile',
#     'https://yhgwyqom.elementor.cloud/1/es/SPAIN/es/arg/Aa/A/ES/argentina/ar/ES9D303ESS/ESS4Z3499SES/82CFGU2554/index.html',
#     'https://mplays.topup-diamonds.com/',
#     'https://aliferlopess.site/new/'
# ]

TEST_URLS = [
    'https://www.obscure.org/',
    'https://www.svpal.org/',
    'https://brooklynartlibrary.org/',
    'https://www.librarieswithoutborders.us/',
    'https://peopleofhope.us/',
    'https://anacostia.si.edu',
    'https://public.resource.org/',
    'https://libraryfreedom.org/',
    'https://www.anthropologie.com/dresses',
    'https://oldnavy.gap.com/browse/women/dresses-and-jumpsuits?cid=15292',
    'https://www.ae.com/us/en/c/women/womens',
    'https://www.ae.com/us/en/c/men/mens',
    'https://www.abercrombie.com/shop/us/womens-new-arrivals/',
    'https://www.levi.com/US/en_US/clothing/women/c/levi_clothing_women',
    'https://www.nike.com/w/womens-clothing-496ucz5e1x6z6ymx6',
    'https://www.target.com/c/dresses-women-s-clothing/-/N-5xtcg',
]
TEST_LABELS = ["BENIGN"] * 16 
assert len(TEST_URLS) == len(TEST_LABELS) == 16

# Phase1 URL preprocessing (exact)
def normalize_url(url):
    url=str(url).strip()
    if not url: return ''
    if not re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*://',url):url='https://'+url
    try:
        p=urlsplit(url); host=(p.hostname or '').lower().rstrip('.')
        if not host:return ''
        scheme=(p.scheme or 'https').lower()
        port=p.port
        netloc=('['+host+']' if ':' in host else host)
        if port and not (scheme=='http' and port==80) and not (scheme=='https' and port==443):netloc+=f':{port}'
        return f'{scheme}://{netloc}{p.path or "/"}'+('?' + p.query if p.query else '')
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


# UPIG network classes (copied from Phase2 Resume notebook)
# CELL 10: Typed graph + multiresolution URL Transformer + full-to-URL distillation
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
        self.num_proj=nn.Sequential(nn.Linear(URL_NUM_DIM,d),nn.GELU(),nn.LayerNorm(d))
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
# 4. Same MobileNetV3 architecture as before; load EVERY trained Phase2 weight STRICTLY.
# NO ImageNet download and NO reinitialization after loading this checkpoint.
class UPIGStage2(UPIG):
    def __init__(self,html_d,image_d,d=128):
        super().__init__(html_d,image_d,d)
        self.image_backbone=mobilenet_v3_small(weights=None)
        self.image_backbone.classifier=nn.Identity()  # original Phase2: 576-d backbone output
        self.image_head=nn.Sequential(nn.Linear(576,image_d),nn.GELU(),nn.LayerNorm(image_d))
        self.visual_imagenet_pretrained=False
    def encode_base(self,b,include_image=True):
        if include_image and 'image_tensor' in b:
            z=self.image_head(self.image_backbone(b['image_tensor']))
        else:
            z=torch.zeros(b['host'].shape[0],IMAGE_FEATURE_DIM,device=b['host'].device)
        x=dict(b);x['image_feat']=z
        return super().encode_base(x)
    def forward(self,b,allow_html=True,allow_image=True):
        enc=self.encode_base(b,include_image=bool(allow_image))
        return self.predict_from_encoded(enc,b,allow_html,allow_image)



# -------------------------------------------------------------
# EXACT model+feature contract from Phase1 and Phase2/Resume
# -------------------------------------------------------------
class UPIGDetector:
    def __init__(self, models_dir: Path, device=DEVICE):
        self.device = device
        p1_path = models_dir / "upig_phase1_best.pt"
        resume_path = models_dir / "upig_phase2_resume_best.pt"
        thresholds_path = models_dir / "decision_thresholds_val.json"
        for p in (p1_path, resume_path, thresholds_path):
            if not p.is_file():
                raise FileNotFoundError(
                    f"Missing {p}. Download Phase1 best checkpoint, Resume best checkpoint "
                    f"and Resume validation thresholds. Phase2 4-epoch checkpoint NOT needed."
                )
        # Checkpoints should be loaded ONLY if produced by you/trusted source.
        p1 = torch.load(p1_path, map_location="cpu", weights_only=False)
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        self.hparams = p1["hparams"]
        assert p1.get("architecture_version") == 4, "Wrong Phase1 architecture"
        assert ck.get("visual_backbone") == "mobilenet_v3_small", "Wrong visual backbone"
        assert ck.get("image_size") == 224, "Wrong image size"
        assert ck.get("phase1_sig") == p1.get("manifest_signatures"), (
            "Phase1 checkpoint is from a DIFFERENT dataset/experiment than Resume"
        )
        assert self.hparams["host_max"] == HOST_MAX
        assert self.hparams["path_max"] == PATH_MAX
        assert self.hparams["html_byte_max"] == HTML_BYTE_MAX
        assert self.hparams["hidden_dim"] == HIDDEN_DIM
        assert self.hparams["html_dim"] == HTML_STRUCT_DIM
        assert self.hparams["image_dim"] == IMAGE_FEATURE_DIM
        self.url_mean = np.asarray(p1["url_scaler_mean"], np.float32)
        self.url_scale = np.asarray(p1["url_scaler_scale"], np.float32)
        self.html_mean = np.asarray(p1["html_scaler_mean"], np.float32)
        self.html_scale = np.asarray(p1["html_scaler_scale"], np.float32)
        assert self.url_mean.shape == self.url_scale.shape == (URL_NUM_DIM,)
        assert self.html_mean.shape == self.html_scale.shape == (HTML_STRUCT_DIM,)
        assert np.all(self.url_scale > 0) and np.all(self.html_scale > 0)
        self.thresholds = json.loads(thresholds_path.read_text(encoding="utf-8-sig"))
        for mode in MODES:
            th = self.thresholds.get(mode)
            if not isinstance(th, (int, float)) or not 0 < float(th) < 1:
                raise ValueError(f"Invalid or missing validation threshold for {mode}: {th}")
            self.thresholds[mode] = float(th)
        self.model = UPIGStage2(HTML_STRUCT_DIM, IMAGE_FEATURE_DIM, HIDDEN_DIM)
        self.model.load_state_dict(ck["state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.epoch = ck["epoch"]
        self.image_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
        ])
        print(f"U-PIG LOADED | resume best epoch={self.epoch} | device={device}")
        print("Thresholds:", self.thresholds)
        print("Model architecture: URL Transformer + HTML Byte CNN + MobileNetV3 + Typed Graph")

    def prepare_input(self, url: str, html: str | None, screenshot: Path | None):
        norm = normalize_url(url)
        if not norm:
            raise ValueError(f"Invalid input URL: {url}")
        host, path = url_parts(norm)
        num = (url_numeric(norm) - self.url_mean) / self.url_scale
        have_html = bool(html and html.strip())
        if have_html:
            html = html[:HTML_LIMIT]  # EXACT training read_html_file(...): first 80k characters
            raw_features, _ = extract_html_features(html, norm)
            html_num = (raw_features - self.html_mean) / self.html_scale
            html_ids = byte_encode(compact_html_signal(html), HTML_BYTE_MAX)
            mismatch = float(raw_features[HTML_KEYS.index("has_cross_host_action")])
        else:
            html_num = np.zeros(HTML_STRUCT_DIM, dtype=np.float32)
            html_ids = np.zeros(HTML_BYTE_MAX, dtype=np.int64)
            mismatch = 0.0
        image = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
        have_image = bool(screenshot and Path(screenshot).is_file())
        if have_image:
            with Image.open(screenshot) as im:
                # EXACT Phase2 preprocessing: preserve full layout with white padding.
                padded = ImageOps.pad(im.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE),
                                      method=Image.Resampling.BILINEAR, color=(255, 255, 255))
                # Phase2 trained on 224px JPEG thumbnails (quality 85), not raw PNGs.
                mem = io.BytesIO()
                padded.save(mem, "JPEG", quality=85, optimize=False)
                mem.seek(0)
                with Image.open(mem) as saved_thumb:
                    image = self.image_transform(saved_thumb.convert("RGB"))
        data = dict(
            host=torch.as_tensor(byte_encode(host, HOST_MAX)[None], device=self.device, dtype=torch.long),
            path=torch.as_tensor(byte_encode(path, PATH_MAX)[None], device=self.device, dtype=torch.long),
            num=torch.as_tensor(num[None], device=self.device, dtype=torch.float32),
            html_bytes=torch.as_tensor(html_ids[None], device=self.device, dtype=torch.long),
            html_struct=torch.as_tensor(html_num[None], device=self.device, dtype=torch.float32),
            image_feat=torch.zeros(1, IMAGE_FEATURE_DIM, device=self.device),
            image_tensor=image.unsqueeze(0).to(self.device),
            edge_mismatch=torch.tensor([mismatch], device=self.device),
            has_html=torch.tensor([float(have_html)], device=self.device),
            has_image=torch.tensor([float(have_image)], device=self.device),
        )
        return data, have_html, have_image

    @torch.inference_mode()
    def predict(self, url: str, html: str | None, screenshot: Path | None):
        batch, has_html, has_image = self.prepare_input(url, html, screenshot)
        mode = "full" if has_html and has_image else (
            "url_html" if has_html else ("url_image" if has_image else "url")
        )
        logits = self.model(batch, allow_html=has_html, allow_image=has_image)
        prob = float(torch.sigmoid(logits.float())[0].item())
        if not np.isfinite(prob) or not 0 <= prob <= 1:
            raise RuntimeError(f"Nonfinite/out-of-bounds model probability: {prob}")
        threshold = self.thresholds[mode]
        return dict(
            mode=mode,
            phishing_probability=prob,
            threshold=threshold,
            prediction="PHISHING" if prob >= threshold else "BENIGN",
        )


# Original crawler from supplied old script; quality/status rules retained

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


def browser_attempt(context, candidate, mode, timeout_ms, shot_path):
    record = dict(url=candidate, method='playwright_stable_' + mode, final_url='',
                  http_status=None, html_status='NOT_CAPTURED', screenshot_status='NOT_CAPTURED',
                  elapsed_s=0, error='', text_chars=0, image_stats={}, stable=False, wait_ms=0)
    start = time.perf_counter()
    page = context.new_page()
    html = None
    image = None
    try:
        page.on('dialog', lambda d: d.dismiss())
        # Media rarely influences rendered phishing-page layout. Leave CSS/images/JS enabled.
        page.route('**/*', lambda route: route.abort() if route.request.resource_type == 'media' else route.continue_())
        try:
            response = page.goto(candidate, wait_until=mode, timeout=timeout_ms)
        except PlaywrightTimeout as exc:
            response = None
            record['error'] = 'navigation timeout: ' + str(exc)[:160]
        record['http_status'] = response.status if response is not None else None
        if response is not None and response.status in (403, 429):
            status = f'HTTP_{response.status}_BLOCKED'
            record['html_status'] = record['screenshot_status'] = status
            return None, None, record
        if response is not None and response.status >= 400:
            status = f'HTTP_{response.status}'
            record['html_status'] = record['screenshot_status'] = status
            return None, None, record
        waited, stable, visible = wait_until_stable(page)
        record['wait_ms'], record['stable'] = waited, stable
        record['final_url'] = page.url
        title = page.title() or ''
        html_candidate = page.content()[:1_000_000]
        good, status, chars = page_quality(html_candidate, visible, title)
        record['html_status'], record['text_chars'] = status, chars
        if status == 'BOT_CHALLENGE':
            record['screenshot_status'] = status
            return None, None, record
        # Capture HTML and image consecutively from the SAME final page.
        if good:
            html = html_candidate
        if status not in ('ERROR_PAGE', 'BOT_CHALLENGE') and (good or len(visible.strip()) >= 20):
            try:
                page.screenshot(path=str(shot_path), full_page=False,
                                animations='disabled', timeout=20000)
                ok, quality, stats = screenshot_quality(shot_path)
                record['image_stats'] = stats
                record['screenshot_status'] = 'CAPTURED_VIEWPORT' if ok else quality
                if ok:
                    image = shot_path
                else:
                    shot_path.unlink(missing_ok=True)
            except Exception as exc:
                record['screenshot_status'] = 'SCREENSHOT_FAILED'
                record['error'] += '; screenshot: ' + str(exc)[:150]
        return html, image, record
    except Exception as exc:
        record['error'] += '; ' + f'{type(exc).__name__}: {str(exc)[:240]}'
        return html, image, record
    finally:
        record['elapsed_s'] = round(time.perf_counter() - start, 2)
        if not record['final_url']:
            try: record['final_url'] = page.url
            except Exception: pass
        page.close()


def request_attempt(session, url, timeout_s):
    record = dict(url=url, method='requests_get', final_url='', http_status=None,
                  html_status='REQUEST_ERROR', screenshot_status='NOT_AVAILABLE',
                  elapsed_s=0, error='', text_chars=0)
    start = time.perf_counter()
    try:
        with session.get(url, timeout=(min(7, timeout_s), timeout_s),
                         allow_redirects=True, stream=True) as response:
            record['final_url'], record['http_status'] = response.url, response.status_code
            if response.status_code in (403, 429):
                record['html_status'] = f'HTTP_{response.status_code}_BLOCKED'
                return None, record
            if response.status_code >= 400:
                record['html_status'] = f'HTTP_{response.status_code}'
                return None, record
            content_type = response.headers.get('content-type', '').lower()
            if content_type and not any(v in content_type for v in ('text/html', 'application/xhtml')):
                record['html_status'] = 'NON_HTML_CONTENT'
                return None, record
            data = bytearray()
            for chunk in response.iter_content(chunk_size=16384):
                data.extend(chunk[:max(0, 1_000_000 - len(data))])
                if len(data) >= 1_000_000:
                    break
            html = bytes(data).decode(response.encoding or 'utf-8', errors='replace')
            ok, status, chars = page_quality(html)
            record['html_status'], record['text_chars'] = status, chars
            return (html if ok else None), record
    except requests.RequestException as exc:
        record['error'] = f'{type(exc).__name__}: {str(exc)[:260]}'
        return None, record
    finally:
        record['elapsed_s'] = round(time.perf_counter() - start, 2)


def capture_both(browser, session, url, html_path, image_path, timeout_ms=25000,
                 max_attempts=3, request_timeout=12, requests_enabled=True):
    """Browser: stable DOM + viewport snapshot; GET fallback for missing HTML.

    Never fabricate successful captures; HTTP blocks/challenges remain unavailable.
    Do not pair browser image with HTML from a different final page.
    """
    attempts = []
    html, screenshot = None, None
    html_info, image_info = None, None
    candidate = normalize_input_url(url)
    stopped_block = False
    if browser is not None:
        for mode in ('domcontentloaded', 'commit')[:max_attempts]:
            ctx = browser.new_context(viewport={'width':1440, 'height':900},
                                      device_scale_factor=1, user_agent=CRAWL_USER_AGENT,
                                      accept_downloads=False, service_workers='block',
                                      ignore_https_errors=True)
            try:
                temp = image_path.parent / (image_path.stem + '_candidate.png')
                b_html, b_shot, info = browser_attempt(ctx, candidate, mode, timeout_ms, temp)
                attempts.append(info)
                if info['html_status'] in CAPTURE_BLOCKED:
                    stopped_block = True
                    break
                if b_html is not None:
                    html, html_info = b_html, info
                if b_shot is not None:
                    b_shot.replace(image_path)
                    screenshot, image_info = image_path, info
                if html is not None and screenshot is not None:
                    break
            finally:
                ctx.close()
    if requests_enabled and html is None and not stopped_block and len(attempts) < max_attempts:
        req_html, info = request_attempt(session, candidate, request_timeout)
        attempts.append(info)
        if info['html_status'] in CAPTURE_BLOCKED:
            stopped_block = True
        if req_html is not None:
            # If browser produced screenshot, GET HTML must correspond to SAME final URL.
            if image_info is None or normalize_input_url(info['final_url']) == normalize_input_url(image_info['final_url']):
                html, html_info = req_html, info
            else:
                info['html_status'] = 'CROSS_MODAL_DIFFERENT_FINAL_URL'
    if html is not None:
        html_path.write_text(html, encoding='utf-8', errors='replace')
    return dict(html=html, screenshot=screenshot, html_info=html_info,
                screenshot_info=image_info, attempts=attempts,
                stopped_on_access_control=stopped_block)


# ============================================================


# -------------------------------------------------------------
# Evaluation + saving: URL fallback is the SAME trained model,
# NOT an M1/M2 ensemble and NOT a fabricated HTML/image value.
# -------------------------------------------------------------
RESULT_COLUMNS = [
    "id", "url", "true_label", "final_url", "http_status",
    "html_status", "screenshot_status", "html_final_url", "image_final_url",
    "cross_modal_same_page", "html_file", "screenshot_file", "attempts",
    "mode", "phishing_probability", "threshold", "prediction", "correct",
    "error", "crawl_notes",
]


def verdict_metrics(rows):
    valid = [r for r in rows if r.get("prediction") in ("PHISHING", "BENIGN")]
    tp = sum(r["prediction"] == "PHISHING" and r["true_label"] == "PHISHING" for r in valid)
    tn = sum(r["prediction"] == "BENIGN" and r["true_label"] == "BENIGN" for r in valid)
    fp = sum(r["prediction"] == "PHISHING" and r["true_label"] == "BENIGN" for r in valid)
    fn = sum(r["prediction"] == "BENIGN" and r["true_label"] == "PHISHING" for r in valid)
    div = lambda n, d: n / d if d else None
    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    f1 = div(2 * tp, 2 * tp + fp + fn)
    return {
        "total": len(rows), "evaluated": len(valid), "unavailable": len(rows) - len(valid),
        "accuracy": div(tp + tn, len(valid)),
        "precision": precision, "recall": recall, "f1": f1,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def save_csv(rows, path):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = row.copy()
            if isinstance(out.get("crawl_notes"), (list, dict)):
                out["crawl_notes"] = json.dumps(out["crawl_notes"], ensure_ascii=False)
            writer.writerow(out)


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


def run(args):
    out = args.out.resolve()
    html_dir, screenshot_dir, detail_dir = (out / "html", out / "screenshots", out / "outputs")
    for d in (html_dir, screenshot_dir, detail_dir):
        d.mkdir(parents=True, exist_ok=True)
    detector = None if args.crawl_only else UPIGDetector(args.models, DEVICE)
    if detector:
        print("Using trained Resume U-PIG (no legacy M1/M2/M3/M4/M5).")
    chosen = set(range(1, min(args.limit, 40) + 1))
    if args.only:
        chosen = {int(x.strip()) for x in args.only.split(",") if x.strip()}
        if not chosen or not chosen.issubset(set(range(1, 41))):
            raise ValueError("--only accepts indices 1..40")
    csv_path = out / "results.csv"
    previous = {}
    if args.resume and csv_path.is_file():
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            previous = {int(r["id"]): r for r in csv.DictReader(f) if r.get("id", "").isdigit()}
    rows = []
    with requests.Session() as session:
        session.headers.update({
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
            "Accept-Language": "en-US,en;q=0.8",
            "User-Agent": CRAWL_USER_AGENT,
        })
        with sync_playwright() as playwright:
            browser = None
            if not args.no_browser:
                try:
                    browser = playwright.chromium.launch(headless=not args.show_browser)
                except Exception as e:
                    print("WARNING: Chromium unavailable; fallback to requests HTML only:", str(e)[:180])
            try:
                for index, url in enumerate(TEST_URLS, 1):
                    if index not in chosen:
                        continue
                    print(f"\n[{index:02d}/40] {url} | given label={TEST_LABELS[index - 1]}", flush=True)
                    html_path = html_dir / f"{index:02d}.html"
                    image_path = screenshot_dir / f"{index:02d}.png"
                    rec = {
                        "id": index, "url": url, "true_label": TEST_LABELS[index - 1],
                        "http_status": None, "html_status": "NOT_CAPTURED",
                        "screenshot_status": "NOT_CAPTURED", "attempts": 0,
                        "mode": None, "prediction": None, "correct": None, "crawl_notes": [],
                    }
                    old = previous.get(index)
                    html = None
                    image = None
                    if old and old.get("url") == url:
                        try:
                            if old.get("html_file") and html_path.is_file():
                                candidate = html_path.read_text(encoding="utf-8", errors="replace")
                                if page_quality(candidate)[0]:
                                    html = candidate
                            if old.get("screenshot_file") and image_path.is_file() and screenshot_quality(image_path)[0]:
                                image = image_path
                            if html is not None or image is not None:
                                rec["html_final_url"] = old.get("html_final_url", "")
                                rec["image_final_url"] = old.get("image_final_url", "")
                                rec["http_status"] = old.get("http_status")
                                rec["final_url"] = old.get("final_url", "")
                        except Exception as e:
                            rec["crawl_notes"].append("CACHE_READ_ERROR: " + repr(e))
                    crawl = None
                    if html is None or image is None:
                        crawl = capture_both(
                            browser, session, url, html_path, image_path,
                            timeout_ms=args.timeout,
                            max_attempts=args.max_attempts,
                            request_timeout=args.requests_timeout,
                            requests_enabled=not args.no_requests,
                        )
                        attempts = crawl.get("attempts", [])
                        rec["attempts"] = len(attempts)
                        rec["crawl_notes"] = attempts
                        info = crawl.get("html_info") or crawl.get("screenshot_info") or (attempts[-1] if attempts else {})
                        rec["http_status"] = info.get("http_status")
                        rec["final_url"] = info.get("final_url", "")
                        if html is None:
                            html = crawl.get("html")
                            if html is not None:
                                rec["html_final_url"] = (crawl.get("html_info") or {}).get("final_url", "")
                        if image is None:
                            image = crawl.get("screenshot")
                            if image is not None:
                                rec["image_final_url"] = (crawl.get("screenshot_info") or {}).get("final_url", "")
                        rec["html_status"] = "CAPTURED" if html is not None else status_from_attempts(attempts, "html")
                        rec["screenshot_status"] = "CAPTURED" if image is not None else status_from_attempts(attempts, "image")
                    else:
                        rec["html_status"] = "CACHED"
                        rec["screenshot_status"] = "CACHED"
                    if html is not None:
                        html_path.write_text(html, encoding="utf-8", errors="replace")
                        rec["html_file"] = str(html_path.relative_to(out))
                    if image is not None:
                        rec["screenshot_file"] = str(image.relative_to(out))
                    # Never combine a screenshot from a DIFFERENT landing page.
                    if html is not None and image is not None:
                        a = rec.get("html_final_url", "")
                        b = rec.get("image_final_url", "")
                        if a and b:
                            match = same_page(a, b)
                            rec["cross_modal_same_page"] = match
                            if not match:
                                rec["crawl_notes"] = {"attempt_history": rec["crawl_notes"],
                                                      "warning": "CROSS_MODAL_DIFFERENT_FINAL_URL"}
                                # Keep HTML (parsed page), remove inconsistent image.
                                image = None
                                rec["screenshot_file"] = None
                                rec["screenshot_status"] = "DIFFERENT_FINAL_URL_SKIPPED"
                        else:
                            rec["cross_modal_same_page"] = None
                    try:
                        if detector:
                            # The entered URL is used exactly as in training of URL features.
                            # A redirected URL is recorded, but NOT silently substituted.
                            result = detector.predict(url, html, image)
                            rec.update(result)
                            rec["correct"] = result["prediction"] == TEST_LABELS[index - 1]
                    except Exception as e:
                        rec["error"] = f"{type(e).__name__}: {str(e)[:350]}"
                        print("  ERROR INFERENCE:", rec["error"], flush=True)
                        # A broken optional modality should NOT stop URL-only scoring.
                        if detector and (html is not None or image is not None):
                            try:
                                result = detector.predict(url, None, None)
                                rec.update(result)
                                rec["correct"] = result["prediction"] == TEST_LABELS[index - 1]
                                rec["error"] += " | fallback URL_ONLY due to preprocessing error"
                            except Exception as e2:
                                rec["error"] += " | URL_ONLY_ERROR: " + repr(e2)
                    if rec["http_status"] is not None:
                        print(f"  HTTP status: {rec['http_status']}")
                    print(f"  Crawl: HTML={rec['html_status']} | Image={rec['screenshot_status']} "
                          f"| attempts={rec['attempts']}", flush=True)
                    if crawl is not None:
                        for attempt in crawl.get("attempts", []):
                            if attempt.get("error"):
                                print("  Crawl error:", attempt["error"], flush=True)
                    if rec.get("prediction"):
                        print(f"  U-PIG: {rec['prediction']} | p_phishing={rec['phishing_probability']:.5f} "
                              f"| mode={rec['mode']} | threshold={rec['threshold']:.2f} "
                              f"| correct={rec['correct']}", flush=True)
                    # Full attempt history, including HTTP 404/403/429 and timeouts.
                    (detail_dir / f"{index:02d}.json").write_text(
                        json.dumps(rec, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
                    rows.append(rec)
                    save_csv(rows, csv_path)  # save after each URL, safe if interrupted
            finally:
                if browser is not None:
                    browser.close()
    summary = {
        "total_urls_selected": len(rows),
        "note": "40 labels are user-supplied historical labels, NOT live verified ground truth",
        "checkpoint_epoch": detector.epoch if detector else None,
        "overall": verdict_metrics(rows),
        "by_mode": {m: verdict_metrics([r for r in rows if r.get("mode") == m]) for m in MODES},
        "mode_counts": dict(Counter(r.get("mode") or "UNAVAILABLE" for r in rows)),
        "http_status_counts": dict(Counter(str(r.get("http_status") or "N/A") for r in rows)),
        "html_status_counts": dict(Counter(r.get("html_status") for r in rows)),
        "screenshot_status_counts": dict(Counter(r.get("screenshot_status") for r in rows)),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + "=" * 75)
    print("U-PIG 40 URL - FINAL SUMMARY")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("CSV:", csv_path)
    print("Detailed crawl logs:", detail_dir)
    print("=" * 75)


def cli():
    parser = argparse.ArgumentParser(description="U-PIG URL+HTML+Screenshot phishing evaluation on 40 given URLs")
    parser.add_argument("--models", type=Path, default=MODEL_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--only", default="", help="Comma-separated URL indices, e.g. 1,21,23")
    parser.add_argument("--timeout", type=int, default=25000)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--requests-timeout", type=int, default=12)
    parser.add_argument("--no-requests", action="store_true")
    parser.add_argument("--no-browser", action="store_true", help="HTML via GET only; screenshot unavailable")
    parser.add_argument("--show-browser", action="store_true")
    parser.add_argument("--crawl-only", action="store_true", help="Only collect HTML/screenshots")
    parser.add_argument("--resume", action="store_true", help="Reuse previously captured valid HTML/screenshots")
    args = parser.parse_args()
    if args.limit < 1 or args.max_attempts < 1 or args.timeout < 1 or args.requests_timeout < 1:
        parser.error("--limit, --max-attempts, --timeout and --requests-timeout must be positive")
    run(args)


if __name__ == "__main__":
    cli()
