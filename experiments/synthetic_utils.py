"""Numerical utilities for sharpness and averaging experiments.
All evaluated mathematical allowances are floating-point values, not interval certificates.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import sys, json, csv, hashlib, time
from functools import lru_cache
import numpy as np
from scipy.special import ndtr, ndtri, roots_legendre, roots_hermitenorm, gammaln
from scipy.stats import chi2, qmc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gaussian_snn.distributions import gaussian_w2_squared
from gaussian_snn.moments import relu_gaussian_moments

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False,sort_keys=True)+'\n',encoding='utf-8')
def table(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
@lru_cache(maxsize=32)
def normal_bins(n):
    e=ndtri(np.linspace(0,1,n+1));d=np.exp(-e*e/2)/np.sqrt(2*np.pi)
    m=n*(d[:-1]-d[1:]);return m,max(0.,1-float(np.mean(m*m)))
def empirical_gaussian(a,m,v):
    z,within=normal_bins(len(a));sd=np.sqrt(max(v,0.))
    return float(np.sqrt(np.mean((np.sort(a)-m-sd*z)**2)+max(v,0.)*within))
def repeat(a,b):return float(np.sqrt(np.mean((np.sort(a)-np.sort(b))**2)))
def projected_scores(a,b,m,c,j=16):
    r=len(m)
    if r==1:return empirical_gaussian(a[:,0],m[0],c[0,0]),empirical_gaussian(b[:,0],m[0],c[0,0]),repeat(a[:,0],b[:,0])
    rng=np.random.default_rng(771);directions=rng.normal(size=(j,r));directions/=np.linalg.norm(directions,axis=1)[:,None]
    ea=[];eb=[];rr=[]
    for d in directions:
        v=float(d@c@d);mu=float(d@m)
        ea.append(empirical_gaussian(a@d,mu,v));eb.append(empirical_gaussian(b@d,mu,v));rr.append(repeat(a@d,b@d))
    return float(np.sqrt(np.mean(np.square(ea)))),float(np.sqrt(np.mean(np.square(eb)))),float(np.sqrt(np.mean(np.square(rr))))
def psdroot(c):
    v,u=np.linalg.eigh((c+c.T)/2);return (u*np.sqrt(np.maximum(v,0.)))@u.T

def mix_quantiles(mu,sd,weights,p,iterations=46):
    mu=np.asarray(mu);sd=np.asarray(sd);weights=np.asarray(weights);weights=weights/weights.sum()
    lo=np.full(len(p),float(mu.min()-14*sd.max()-4));hi=np.full(len(p),float(mu.max()+14*sd.max()+4))
    for _ in range(iterations):
        x=(lo+hi)/2
        cdf=np.zeros(len(p))
        for first in range(0,len(mu),1024):
            last=first+1024
            cdf+=ndtr((x[:,None]-mu[None,first:last])/sd[None,first:last])@weights[first:last]
        below=cdf<p;lo=np.where(below,x,lo);hi=np.where(below,hi,x)
    return (lo+hi)/2

def quantile_distance(mu,sd,w,mean,var,order=512):
    x,wt=roots_legendre(order);p=(x+1)/2;wt=wt/2
    q=mix_quantiles(mu,sd,w,p);g=mean+np.sqrt(var)*ndtri(p)
    return float(np.sqrt(wt@((q-g)**2))),p,q,wt

def width_mixture(n,order):
    low,high=np.log(chi2.ppf([1e-14,1-1e-14],n)/n)
    x,w=roots_legendre(order);t=low+(x+1)*(high-low)/2;v=np.exp(t)
    k=n/2
    logdensity=k*np.log(n/2)-gammaln(k)+k*t-n*v/2
    weights=w*(high-low)/2*np.exp(logdensity)
    return np.zeros(order),np.sqrt(v),weights

def width_cond(n):
    return float(np.sqrt(max(0.,2*(-np.expm1(.5*np.log(2/n)+gammaln((n+1)/2)-gammaln(n/2))))))
def noise_moments(e,activation):
    if activation=='identity':return 1.,3*e*e+e**4
    if activation=='boundary':return e/np.sqrt(2*np.pi),e*e*(.5-1/(2*np.pi))
    a=1/e;f=np.exp(-a*a/2)/np.sqrt(2*np.pi);p=ndtr(a)
    u=e*f+p;s2=(1+e*e)*p+e*f
    v=s2-u*u
    return float(u),float(v+e*e*s2+e*e)
def noise_mixture(e,activation,order):
    if activation=='identity':
        t,w=roots_hermitenorm(order);w/=np.sqrt(2*np.pi);a=1+e*t
        return t,np.sqrt(a*a+1),w
    low=max(-12.,-1/e);x,w=roots_legendre(order)
    t=low+(x+1)*(12-low)/2;weights=w*(12-low)/2*np.exp(-t*t/2)/np.sqrt(2*np.pi)
    a=1+e*t
    return np.r_[((a-1)/e),-1/e],np.r_[np.sqrt(a*a+1),1.],np.r_[weights,ndtr(-1/e)]

def family_moments(M,b,C,m,B,tau,rho,bias_sd,activation='identity',tight=False):
    r,d=M.shape
    diag=None
    if activation=='relu':
        o=relu_gaussian_moments(m,C,quadrature_order=32 if tight else 16,max_quadrature_order=256 if tight else 128,quadrature_atol=1e-12 if tight else 1e-10,quadrature_rtol=1e-10 if tight else 1e-8)
        u,S=o.mean,o.covariance
        sd=np.sqrt(np.maximum(np.diag(C),0));D=np.where(sd>0,ndtr(np.divide(m,sd,out=np.zeros_like(m),where=sd>0)),0.)
        diag=o.diagnostics
    else:u,S,D=m,C,np.ones(d)
    a=(1-rho)*tau*tau/d;bb=rho*tau*tau/d
    interaction=a*np.trace(S)*np.eye(r)+bb*(B@S@B.T)
    common=np.sqrt(rho)*(tau/np.sqrt(d)*(B@u)+bias_sd*np.ones(r))
    J=((1-rho)*(tau*tau/d*(u@u)+bias_sd*bias_sd))*np.eye(r)+np.outer(common,common)
    K=M@(D[:,None]*C*D[None,:])@M.T+J
    R=M@(S-D[:,None]*C*D[None,:])@M.T+interaction
    R=(R+R.T)/2;out=K+R
    rr=max(0.,float(np.trace(R)));bures=gaussian_w2_squared(np.zeros(r),K,np.zeros(r),out)
    omega=a*r*np.eye(d)+bb*B.T@B
    L=float(np.sqrt(max(0.,np.linalg.eigvalsh(M.T@M+omega)[-1])))
    return M@u+b,out,float(np.sqrt(2*rr)),float(np.sqrt(rr+min(rr,max(0.,bures)))),L,K,R,diag

def analytic_cond_upper(M,B,C,tau,rho):
    r,d=M.shape;a=(1-rho)*tau*tau/d;bb=rho*tau*tau/d
    bar=M@C@M.T+a*np.trace(C)*np.eye(r)+bb*B@C@B.T
    eigen,U=np.linalg.eigh((bar+bar.T)/2);keep=eigen>1e-12*max(1.,eigen[-1])
    if not keep.any():return 0.,0.,bar
    Mr=U[:,keep].T@M;Br=U[:,keep].T@B;s=keep.sum();C2=C@C
    A=Mr@C2@Mr.T;D=Br@C2@Br.T;T=Mr@C@Br.T;F=Br@C@Br.T
    E=np.eye(s);var=(a*(np.diag(A)[:,None]+np.diag(A)[None,:]+2*E*A)+bb*(T+T.T)**2+a*a*(1+E)*np.trace(C2)+a*bb*(np.diag(D)[:,None]+np.diag(D)[None,:]+2*E*D)+2*bb*bb*F*F)
    variance=float(max(0.,var.sum()));squared=min(2*np.trace(bar),variance/eigen[keep][0])
    return float(np.sqrt(max(0.,squared))),variance,bar

def conditional_costs(M,B,C,tau,rho,count,seed):
    r,d=M.shape;power=int(np.log2(count));assert 2**power==count
    raw=qmc.Sobol(r*d+1,scramble=True,seed=seed).random_base2(power)
    raw=ndtri(np.clip(raw,np.finfo(float).eps,1-np.finfo(float).eps))
    coef=tau/np.sqrt(d)
    a=(1-rho)*tau*tau/d;bb=rho*tau*tau/d
    bar=M@C@M.T+a*np.trace(C)*np.eye(r)+bb*B@C@B.T
    root=psdroot(bar);trbar=np.trace(bar);cf=psdroot(C);costs=[];minimum=0.;negative=0
    for start in range(0,count,256):
        z=raw[start:start+256];W=M[None,:,:]+coef*(np.sqrt(1-rho)*z[:,:r*d].reshape(-1,r,d)+np.sqrt(rho)*z[:,-1,None,None]*B[None,:,:])
        wc=W@cf;cov=wc@wc.transpose(0,2,1)
        eig=np.linalg.eigvalsh(root[None,:,:]@cov@root[None,:,:]);minimum=min(minimum,float(eig.min()))
        values=np.trace(cov,axis1=1,axis2=2)+trbar-2*np.sqrt(np.maximum(eig,0.)).sum(axis=1)
        negative+=int((values<0).sum());costs.extend(np.maximum(values,0.))
    return np.array(costs),dict(minimum_bures_eigenvalue=minimum,negative_distance_clips=negative)

def sample_affine(values,M,b,B,tau,rho,bias_sd,rng,activation='identity'):
    a=np.maximum(values,0.) if activation=='relu' else values
    r,d=M.shape
    v=(1-rho)*(tau*tau/d*np.sum(a*a,axis=1)+bias_sd*bias_sd)
    common=np.sqrt(rho)*(tau/np.sqrt(d)*a@B.T+bias_sd)
    return a@M.T+b+rng.normal(size=(len(a),r))*np.sqrt(v[:,None])+rng.normal(size=(len(a),1))*common

def self_checks():
    for n in (1,2,8,64):
        M=np.zeros((1,n));B=np.ones_like(M);C=np.eye(n)
        up,var,bar=analytic_cond_upper(M,B,C,1.,0.)
        assert abs(up-np.sqrt(2/n))<1e-12
        _,_,basic,ref,_,_,_,_=family_moments(M,np.zeros(1),C,np.zeros(n),B,1.,0.,0.)
        assert abs(basic-np.sqrt(2))<1e-12 and abs(ref-basic)<1e-12
    M=np.array([[1.,2.],[0.,-1.]]);C=np.diag([1.,0.]);B=np.ones_like(M)
    up,_,_=analytic_cond_upper(M,B,C,0.,0.)
    cost,_=conditional_costs(M,B,C,0.,0.,128,2)
    assert up<1e-12 and np.max(cost)<1e-12
    mu,sd,w=width_mixture(2,128);p=np.array([.1,.25,.5,.75,.9]);q=mix_quantiles(mu,sd,w,p)
    laplace=np.where(p<.5,np.log(2*p)/np.sqrt(2),-np.log(2*(1-p))/np.sqrt(2))
    assert np.max(abs(q-laplace))<1e-7
    print('Analytic case and quantile self-checks passed',flush=True)