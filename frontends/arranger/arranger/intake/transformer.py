"""Normalize static token views and attention semantics before DSL planning.

Index maps prove the head/GQA views; masks have a separate binary algebra.
Neither path uses model names, observed model outputs or generated answers.
"""

from dataclasses import dataclass
import math
import numpy as np

from .graph import Graph, Node, TensorInfo
from .masks import MaskError, recognize


class Unsupported(ValueError):
    pass


@dataclass
class View:
    root: str
    L: int
    D: int
    index: np.ndarray
    sign: np.ndarray
    score: bool = False


_FLOAT_DTYPES = ('torch.float16', 'torch.bfloat16', 'torch.float32', 'torch.float64')


def _patch_stem(graph, cat):
    """Match a single image projection and its static prefix token."""
    if (cat.op != 'concat' or cat.attrs.get('axis') != 1 or len(cat.inputs) != 2
            or cat.inputs[0] not in graph.weights):
        return None
    trans = graph.producer(cat.inputs[1])
    if not trans or trans.op != 'permute' or tuple(trans.attrs['dims']) != (0, 2, 1):
        return None
    flat = graph.producer(trans.inputs[0])
    if not flat or flat.op not in ('reshape', 'flatten'):
        return None
    conv = graph.producer(flat.inputs[0])
    if not conv or conv.op != 'conv2d' or conv.inputs[0] not in graph.inputs:
        return None
    return conv


class Normalizer:
    def __init__(self, graph):
        self.original=graph
        self.graph=Graph(graph.name,[],{},dict(graph.weights),list(graph.inputs),[])
        self.cache={};self.masks=set()
        for name in graph.inputs:
            t=graph.tensors[name]
            self.graph.tensors[name]=t
            if len(t.shape)==3 and t.shape[0]==1:
                self.cache[name]=self.view(name,t.shape[1],t.shape[2],t.shape)
            elif len(t.shape)==2 and t.shape[0]==1:
                self.masks.add(name)
                self.graph.tensors[name]=TensorInfo(name,t.shape,'mask')
        self.active=None
        self._uid=0

    def _fresh(self, prefix):
        self._uid+=1
        return f'{prefix}_{self._uid}'

    def _require_canonical_score(self, view):
        if not view.score:
            raise Unsupported('暂不支持 non-score view')
        root_shape=self.graph.tensors[view.root].shape
        if (len(root_shape)!=4 or view.index.ndim<3
                or view.index.shape[-2:]!=root_shape[-2:]
                or math.prod(view.index.shape[:-2])!=root_shape[1]
                or view.index.size!=math.prod(root_shape)
                or not np.array_equal(view.index.reshape(-1),np.arange(view.index.size))
                or not np.all(view.sign==1)):
            raise Unsupported('暂不支持 non-canonical score view (transpose/slice/sign/broadcast on attention scores)')
        return view.root,root_shape

    def view(self, name, L, D, shape, *, index=None, sign=None, score=False):
        index=np.arange(math.prod(shape)).reshape(shape) if index is None else index
        return View(name,L,D,index,np.ones(index.shape,dtype=np.int8) if sign is None else sign,score)

    def emit(self, node, op, inputs, attrs, shape, *, name=None):
        name=name or node.outputs[0]
        self.graph.nodes.append(Node(f'n{len(self.graph.nodes)}',op,list(inputs),[name],attrs,node.src))
        self.graph.tensors[name]=TensorInfo(name,tuple(shape),'act')
        return name

    def shape(self, name):
        return self.original.tensors[name].shape

    def strip_cast(self, name):
        node=self.original.producer(name)
        while node is not None and node.op in ('cast','identity'):
            if node.op=='cast' and node.attrs['dtype'] not in _FLOAT_DTYPES:
                raise Unsupported('暂不支持 non-floating cast')
            name=node.inputs[0];node=self.original.producer(name)
        return name

    def depends_only_on_mask(self, name):
        if name in self.original.weights:return True
        if name in self.original.inputs:return name in self.masks
        node=self.original.producer(name)
        return node is not None and all(self.depends_only_on_mask(v) for v in node.inputs)

    def _token_map_candidates(self, view, *, allow_subset=False):
        if view.score:
            raise Unsupported('暂不支持 score layout in a token operation')
        candidates=[]
        for axis,size in enumerate(view.index.shape):
            if size>view.L:continue
            index=np.moveaxis(view.index,axis,0).reshape(size,-1)
            if allow_subset:
                if index.shape[1]==0 or index.shape[1]>=view.D:continue
            else:
                if index.shape[1]!=view.D:continue
            if np.all(index//view.D == (index//view.D)[:,:1]):
                candidates.append((index,np.moveaxis(view.sign,axis,0).reshape(size,-1)))
        return candidates

    def canonical_map(self, view, *, allow_subset=False):
        candidates=self._token_map_candidates(view,allow_subset=False)
        if not candidates and allow_subset:
            candidates=self._token_map_candidates(view,allow_subset=True)
        if not candidates:
            raise Unsupported('暂不支持 view: only token/head split, merge and static last-axis shuffle are lowerable')
        return candidates[0]

    def _emit_sliced_linear(self, prod, rows, view_L, sel, sgn, node, suffix):
        uid=self._fresh(suffix)
        src=prod.inputs[0]
        L_sub=len(rows)
        if not np.array_equal(rows,np.arange(view_L)):
            if not len(rows) or not np.array_equal(rows,np.arange(rows[0],rows[0]+len(rows))):
                raise Unsupported('暂不支持 noncontiguous token view')
            src_D=self.graph.tensors[src].shape[-1]
            src=self.emit(node,'slice',[src],dict(axis=1,start=int(rows[0]),end=int(rows[-1])+1,step=1),
                          (1,L_sub,src_D),name=f'{node.outputs[0]}.{uid}.tokens')
        w_orig=self.graph.weights[prod.attrs['weight']]
        sgn_f=np.asarray(sgn,dtype=np.float64)
        w_key=f'u4.split.{prod.id}.{node.id}.{uid}.weight'
        self.graph.weights[w_key]=np.array(w_orig[sel]*sgn_f[:,None],dtype=np.float64)
        attrs=dict(weight=w_key)
        if prod.attrs.get('bias') is not None:
            b_orig=self.graph.weights[prod.attrs['bias']]
            b_key=f'u4.split.{prod.id}.{node.id}.{uid}.bias'
            self.graph.weights[b_key]=np.array(b_orig[sel]*sgn_f,dtype=np.float64)
            attrs['bias']=b_key
        else:
            attrs['bias']=None
        D_sub=len(sel)
        out=self.emit(node,'linear',[src],attrs,(1,L_sub,D_sub),name=f'{node.outputs[0]}.{uid}')
        return out,L_sub,D_sub

    def materialize(self, view, node):
        exact=self._token_map_candidates(view,allow_subset=False)
        if exact:
            index,sign=exact[0]
            rows=index[:,0]//view.D
            root=view.root;L=len(index)
            if not np.array_equal(rows,np.arange(view.L)):
                if not len(rows) or not np.array_equal(rows,np.arange(rows[0],rows[0]+len(rows))):
                    raise Unsupported('暂不支持 noncontiguous token view')
                root=self.emit(node,'slice',[root],dict(axis=1,start=int(rows[0]),end=int(rows[-1])+1,step=1),
                               (1,L,view.D),name=self._fresh(node.outputs[0]+'.tokens'))
            local=index%view.D
            if not np.all(local==local[:1]) or not np.all(sign==sign[:1]):
                raise Unsupported('暂不支持 token-dependent static reorder')
            if not np.array_equal(local[0],np.arange(view.D)) or not np.all(sign==1):
                root=self.emit(node,'shuffle',[root],dict(index=tuple(map(int,local[0])),sign=tuple(map(int,sign[0]))),
                               (1,L,view.D),name=self._fresh(node.outputs[0]+'.shuffle'))
            return root,L,view.D
        subset=self._token_map_candidates(view,allow_subset=True)
        prod=self.graph.producer(view.root)
        if subset and prod is not None and prod.op=='linear':
            index,sign=subset[0]
            rows=index[:,0]//view.D
            local=index%view.D
            if np.all(local==local[:1]) and np.all(sign==sign[:1]):
                return self._emit_sliced_linear(prod,rows,view.L,local[0],sign[0],node,'sub')
        raise Unsupported('暂不支持 view: only token/head split, merge and static last-axis shuffle are lowerable')

    def _ensure_head_view(self, view, node, target_H, target_L, dh, *, transposed=False, suffix='proj'):
        prod=self.graph.producer(view.root)
        if prod is None or prod.op!='linear' or view.L!=target_L:
            return view
        idx=view.index.reshape(target_H,dh,target_L).transpose(0,2,1) if transposed else view.index.reshape(target_H,target_L,dh)
        sgn=view.sign.reshape(target_H,dh,target_L).transpose(0,2,1) if transposed else view.sign.reshape(target_H,target_L,dh)
        expected_rows=np.arange(target_L)[None,:,None]
        if not np.array_equal(idx//view.D,np.broadcast_to(expected_rows,idx.shape)):
            return view
        h_local=idx[:,0,:]%view.D
        h_sign=sgn[:,0,:]
        if not (np.all(idx%view.D==h_local[:,None,:]) and np.all(sgn==h_sign[:,None,:])):
            return view
        h_kv=target_H
        for cand in range(1,target_H+1):
            if target_H%cand!=0:continue
            rep=target_H//cand
            base_l=h_local[::rep]
            base_s=h_sign[::rep]
            if np.array_equal(np.repeat(base_l,rep,axis=0),h_local) and np.array_equal(np.repeat(base_s,rep,axis=0),h_sign):
                h_kv=cand
                break
        rep=target_H//h_kv
        sel=h_local[::rep].reshape(h_kv*dh)
        sgn_flat=h_sign[::rep].reshape(h_kv*dh)
        out,L_sub,D_sub=self._emit_sliced_linear(prod,np.arange(target_L),view.L,sel,sgn_flat,node,suffix)
        new_idx=np.arange(L_sub*D_sub).reshape(L_sub,h_kv,dh).transpose(1,0,2)
        new_idx=np.repeat(new_idx,rep,axis=0)
        if transposed:
            new_idx=new_idx.transpose(0,2,1)
        return self.view(out,L_sub,D_sub,view.index.shape,index=new_idx.reshape(view.index.shape))

    def materialized_view(self, root, view, L, D, shape):
        """Describe newly computed values after their old view was consumed.

        The emitted token matrix already contains any feature permutation and
        signs.  Its logical tensor axes remain in the source tensor's order,
        while its feature coordinates now refer to the new matrix.
        """
        index, _ = self.canonical_map(view, allow_subset=(D != view.D))
        for axis, size in enumerate(view.index.shape):
            transformed = np.moveaxis(view.index, axis, 0)
            if (size == L and transformed.size == L*D
                    and np.array_equal(transformed.reshape(L, D), index)):
                coordinates = np.arange(L*D).reshape(transformed.shape)
                coordinates = np.moveaxis(coordinates, 0, axis).reshape(shape)
                return self.view(root, L, D, shape, index=coordinates)
        raise Unsupported('暂不支持 materialized token axis mapping')

    def pointwise_constant(self, node, view, value, *, D=None):
        value=np.broadcast_to(value,self.shape(node.outputs[0]))
        if view.score:
            return value.reshape(self.graph.tensors[view.root].shape)
        eff_D=view.D if D is None else D
        index,sign=self.canonical_map(view, allow_subset=(eff_D != view.D))
        # Interpret public data in the same logical token/head order as x.
        for axis,size in enumerate(view.index.shape):
            transformed=np.moveaxis(view.index,axis,0).reshape(size,-1)
            if transformed.shape==index.shape and np.array_equal(transformed,index):
                result=np.moveaxis(value,axis,0).reshape(size,-1)
                return result.reshape(1,size,eff_D)
        raise Unsupported('暂不支持 public position-constant view')

    def _match_rms_core(self, end):
        if end is None or end.op!='mul' or len(end.inputs)!=2:return None
        for source,inverse in (end.inputs,end.inputs[::-1]):
            inv=self.original.producer(self.strip_cast(inverse))
            if inv is None or inv.op!='act':continue
            if inv.attrs['fn']=='rsqrt':
                add_in=inv.inputs[0]
            elif inv.attrs['fn']=='reciprocal':
                sq_root=self.original.producer(self.strip_cast(inv.inputs[0]))
                if sq_root is None or sq_root.op!='act' or sq_root.attrs.get('fn')!='sqrt':continue
                add_in=sq_root.inputs[0]
            else:
                continue
            add=self.original.producer(add_in)
            if add is None or add.op!='add' or 'scalar' not in add.attrs:continue
            mean=self.original.producer(add.inputs[0])
            if mean is None or mean.op!='mean' or not mean.attrs['keepdim']:continue
            square=self.original.producer(mean.inputs[0])
            if square is None:continue
            src_clean=self.strip_cast(source)
            if square.op=='act' and square.attrs.get('fn')=='pow' and square.attrs.get('exponent')==2:
                sq_in=square.inputs[0]
                if self.strip_cast(sq_in)!=src_clean:continue
            elif square.op=='mul' and len(square.inputs)==2:
                sq_in=square.inputs[0]
                if self.strip_cast(square.inputs[0])!=src_clean or self.strip_cast(square.inputs[1])!=src_clean:continue
            else:
                continue
            if tuple(mean.attrs['axes'])!=(len(self.shape(sq_in))-1,):continue
            group_size=int(self.shape(sq_in)[-1])
            return src_clean,add.attrs['scalar'],group_size
        return None

    def rms_pattern(self, node):
        if node.op=='mul' and 'const' in node.attrs:
            end=self.original.producer(self.strip_cast(node.inputs[0]))
            core=self._match_rms_core(end)
            if core is not None:
                source,eps,group_size=core
                return source,node.attrs['const'],eps,group_size
        if node.op=='mul' and len(node.inputs)==2:
            core=self._match_rms_core(node)
            if core is not None:
                source,eps,group_size=core
                return source,None,eps,group_size
        return None

    def patch_stem(self, cat, conv):
        # A zero prefix is packed before encryption. The public projection
        # adds the real CLS at that position and the conv bias everywhere else.
        a = conv.attrs
        source, = conv.inputs
        kernel = self.original.weights[a['weight']]
        width, channels, ph, pw = kernel.shape
        n, c, h, w = self.shape(source)
        if (n != 1 or c != channels or a['groups'] != 1 or tuple(a['stride']) != (ph, pw)
                or tuple(a['padding']) != (0, 0) or tuple(a['dilation']) != (1, 1)
                or h % ph or w % pw):
            raise Unsupported('ViT patch projection requires non-overlapping unpadded image tiles')
        length = 1 + (h // ph) * (w // pw)
        shape = (1, length, width)
        cls = self.original.weights[cat.inputs[0]]
        if cls.shape != (1, 1, width) or self.shape(cat.outputs[0]) != shape:
            raise Unsupported('ViT patch sequence must have exactly one static CLS prefix')
        tag = self._fresh('vit')
        tokens = self.emit(conv, 'patchify', [source], dict(patch=(ph, pw)),
                           (1, length, channels * ph * pw), name=tag + '_tokens')
        self.graph.weights[tag + '.weight'] = kernel.reshape(width, -1)
        projected = self.emit(conv, 'linear', [tokens], dict(weight=tag + '.weight'),
                              shape, name=tag + '_projection')
        bias = np.zeros(shape, dtype=np.float64)
        bias[:, :1] = cls
        if a.get('bias') is not None:
            bias[:, 1:] = self.original.weights[a['bias']]
        self.graph.weights[tag + '.bias'] = bias
        out = self.emit(cat, 'add', [projected], dict(const=tag + '.bias'), shape)
        return self.view(out, length, width, shape)

    def get(self, name):
        if name in self.cache:return self.cache[name]
        node=self.original.producer(name)
        if node is None:raise Unsupported('暂不支持 non-token input '+name)
        self.active=node
        a=node.attrs;shape=self.shape(name)
        rms=self.rms_pattern(node)
        if rms is not None:
            source,w,eps,group_size=rms
            src_view=self.get(source)
            root,L,D=self.materialize(src_view,node)
            if group_size<=0 or D%group_size!=0:
                raise Unsupported(f'rmsnorm group_size={group_size} does not divide width {D}')
            w_arr=self.original.weights.get(w) if w is not None else None
            if w_arr is not None and tuple(w_arr.shape)!=(group_size,):
                raise Unsupported(f'rmsnorm weight shape {tuple(w_arr.shape)} != ({group_size},)')
            attrs=dict(weight=w,eps=eps)
            if group_size!=D:
                # Verify that each logical group of length group_size stays contiguous in the materialized row.
                index,_=self.canonical_map(src_view, allow_subset=(D != src_view.D))
                expected=np.arange(L*D).reshape(L,D)
                if not np.array_equal(index,expected):
                    # Check per-group contiguity inside the source view's trailing axis.
                    src_idx=src_view.index.reshape(-1,group_size)
                    diffs=np.diff(src_idx,axis=-1)
                    if not (np.all(diffs==1) and np.all(src_idx[:,0]%group_size==0)):
                        raise Unsupported('暂不支持 non-contiguous grouped rmsnorm view')
                attrs['group_size']=group_size
            out=self.emit(node,'rmsnorm',[root],attrs,(1,L,D))
            result=self.materialized_view(out,src_view,L,D,shape)
        elif node.op=='split':
            x=self.get(node.inputs[0])
            out_idx=node.outputs.index(name)
            sizes=a['sizes']
            start=sum(sizes[:out_idx])
            end=start+sizes[out_idx]
            parts=[slice(None)]*x.index.ndim
            parts[a['axis']]=slice(start,end,1)
            result=View(x.root,x.L,x.D,x.index[tuple(parts)],x.sign[tuple(parts)],x.score)
        elif node.op in ('reshape','permute','broadcast','slice','cast','identity'):
            x=self.get(node.inputs[0]);index=x.index;sign=x.sign
            if node.op=='reshape':index=index.reshape(shape);sign=sign.reshape(shape)
            elif node.op=='permute':index=index.transpose(a['dims']);sign=sign.transpose(a['dims'])
            elif node.op=='broadcast':index=np.broadcast_to(index,shape);sign=np.broadcast_to(sign,shape)
            elif node.op=='slice':
                parts=[slice(None)]*index.ndim;parts[a['axis']]=slice(a['start'],a['end'],a['step'])
                index=index[tuple(parts)];sign=sign[tuple(parts)]
            elif node.op=='cast' and a['dtype'] not in _FLOAT_DTYPES:
                raise Unsupported('暂不支持 non-floating cast')
            result=View(x.root,x.L,x.D,index,sign,x.score)
        elif node.op == 'concat' and (conv := _patch_stem(self.original, node)) is not None:
            result = self.patch_stem(node, conv)
        elif node.op=='concat':
            parts=[self.get(v) for v in node.inputs]
            if any(v.score for v in parts):
                raise Unsupported('暂不支持 concatenating score views')
            if len({v.root for v in parts})!=1:
                raise Unsupported('暂不支持 nonstatic/cross-token concatenation')
            x=parts[0]
            result=View(x.root,x.L,x.D,np.concatenate([v.index for v in parts],axis=a['axis']),
                        np.concatenate([v.sign for v in parts],axis=a['axis']))
        elif node.op=='mul' and a.get('scalar')==-1:
            x=self.get(node.inputs[0])
            if x.score:
                root,s=self._require_canonical_score(x)
                key='u4.public.'+node.id
                self.graph.weights[key]=np.full(s,-1.0,dtype=np.float64)
                out=self.emit(node,'mul',[root],dict(const=key),s)
                result=self.view(out,x.L,x.D,shape,score=True)
            else:
                result=View(x.root,x.L,x.D,x.index,-x.sign,False)
        elif node.op=='linear':
            x=self.get(node.inputs[0]);root,L,D=self.materialize(x,node)
            O=self.original.weights[a['weight']].shape[0]
            out=self.emit(node,'linear',[root],dict(a),(1,L,O))
            result=self.view(out,L,O,shape)
        elif node.op in ('layernorm','act'):
            x=self.get(node.inputs[0]);root,L,D=self.materialize(x,node)
            if node.op=='layernorm' and tuple(a['normalized_shape'])!=(D,):
                raise Unsupported('暂不支持 normalization outside the last token dimension')
            if node.op=='act' and a.get('fn')=='pow' and a.get('exponent')==2.0:
                out=self.emit(node,'mul',[root,root],{},(1,L,D))
            else:
                out=self.emit(node,node.op,[root],dict(a),(1,L,D))
            result=self.materialized_view(out,x,L,D,shape)
        elif node.op in ('add','sub','mul'):
            x=self.get(node.inputs[0])
            if (node.op=='mul' and len(node.inputs)==1 and not x.score and 'scalar' in a
                    and not self._token_map_candidates(x, allow_subset=False)
                    and not self._token_map_candidates(x, allow_subset=True)):
                scalar_val=float(a['scalar'])
                if not math.isfinite(scalar_val):
                    raise Unsupported('暂不支持 non-finite public constant')
                # Uniform scalar multiplication commutes with broadcast/repeat/transpose views (e.g. GQA SDPA scaling).
                key='u4.public.'+node.id
                self.graph.weights[key]=np.full((1,x.L,x.D),scalar_val,dtype=np.float64)
                out=self.emit(node,'mul',[x.root],dict(const=key),(1,x.L,x.D))
                result=View(out,x.L,x.D,x.index.copy(),x.sign.copy(),False)
                self.cache[name]=result
                return result
            if x.score:
                self._require_canonical_score(x)
                root,L,D=x.root,x.L,x.D
            else:root,L,D=self.materialize(x,node)
            attrs=dict(a)
            inputs=[root]
            if len(node.inputs)==2:
                other=self.get(node.inputs[1])
                otherroot,otherL,otherD=self.materialize(other,node)
                if (L,D)!=(otherL,otherD):raise Unsupported('暂不支持 token broadcast between encrypted features')
                inputs.append(otherroot)
            else:
                value=self.original.weights[a['const']] if 'const' in a else np.asarray(a['scalar'])
                if not np.all(np.isfinite(value)):
                    raise Unsupported('暂不支持 non-finite public constant')
                value=self.pointwise_constant(node,x,value,D=D)
                key='u4.public.'+node.id
                self.graph.weights[key]=np.array(value,dtype=np.float64)
                attrs=dict(const=key)
                if a.get('reverse'):
                    attrs['reverse']=True
            if x.score:
                outshape=self.graph.tensors[root].shape
            else:outshape=(1,L,D)
            out=self.emit(node,node.op,inputs,attrs,outshape)
            result=(self.view(out,L,D,shape,index=x.index.copy(),score=True) if x.score
                    else self.materialized_view(out,x,L,D,shape))
        elif node.op=='matmul':
            left,right=[self.get(v) for v in node.inputs]
            if left.score:
                _,s=self._require_canonical_score(left)
                H,L,K=s[1:]
                vshape=self.shape(node.inputs[1]);dh=vshape[-1]
                Hkv=right.D//dh
                need_v_slice=(not Hkv or H%Hkv or right.D!=Hkv*dh or right.L!=K)
                if not need_v_slice:
                    expected=np.arange(right.L*right.D).reshape(right.L,Hkv,dh).transpose(1,0,2)
                    expected=np.repeat(expected,H//Hkv,axis=0)
                    need_v_slice=not (np.array_equal(right.index.reshape(H,K,dh),expected) and np.all(right.sign==1))
                if need_v_slice:
                    right=self._ensure_head_view(right,node,H,K,dh,transposed=False,suffix='v')
                    Hkv=right.D//dh
                expected=np.arange(right.L*right.D).reshape(right.L,Hkv,dh).transpose(1,0,2)
                expected=np.repeat(expected,H//Hkv,axis=0)
                if not Hkv or H%Hkv or not np.array_equal(right.index.reshape(H,K,dh),expected) or not np.all(right.sign==1):
                    raise Unsupported('暂不支持 V head/GQA view')
                out=self.emit(node,'matmul',[left.root,right.root],dict(transpose_b=False,heads=H,kv_heads=Hkv,scale=None),
                              (1,L,H*dh))
                index=np.arange(L*H*dh).reshape(L,H,dh).transpose(1,0,2).reshape(shape)
                result=self.view(out,L,H*dh,shape,index=index)
            else:
                qshape=self.shape(node.inputs[0]);kshape=self.shape(node.inputs[1])
                H=math.prod(qshape[:-2]);L,dh=qshape[-2:];K=kshape[-1]
                q_expected=np.arange(L*H*dh).reshape(L,H,dh).transpose(1,0,2)
                if (left.D!=H*dh or left.L!=L or not np.array_equal(left.index.reshape(H,L,dh),q_expected)
                        or not np.all(left.sign==1)):
                    left=self._ensure_head_view(left,node,H,L,dh,transposed=False,suffix='q')
                Hkv=right.D//dh
                need_k_slice=(not Hkv or H%Hkv or right.D!=Hkv*dh or right.L!=K)
                if not need_k_slice:
                    k_expected=np.arange(K*right.D).reshape(K,Hkv,dh).transpose(1,2,0)
                    k_expected=np.repeat(k_expected,H//Hkv,axis=0)
                    need_k_slice=not (np.array_equal(right.index.reshape(H,dh,K),k_expected) and np.all(right.sign==1))
                if need_k_slice:
                    right=self._ensure_head_view(right,node,H,K,dh,transposed=True,suffix='k')
                    Hkv=right.D//dh
                if not Hkv or H%Hkv or left.D!=H*dh or left.L!=L or right.L!=K:
                    raise Unsupported('暂不支持 Q/K attention dimensions')
                q=np.arange(L*left.D).reshape(L,H,dh).transpose(1,0,2)
                k=np.arange(K*right.D).reshape(K,Hkv,dh).transpose(1,2,0)
                k=np.repeat(k,H//Hkv,axis=0)
                if (not np.array_equal(left.index.reshape(H,L,dh),q) or not np.array_equal(right.index.reshape(H,dh,K),k)
                        or not np.all(left.sign==1) or not np.all(right.sign==1)):
                    raise Unsupported('暂不支持 Q/K head split/transpose/GQA view')
                out=self.emit(node,'matmul',[left.root,right.root],dict(transpose_b=True,heads=H,kv_heads=Hkv,scale=None),
                              (1,H,L,K))
                result=self.view(out,L,H*K,shape,score=True)
        elif node.op=='softmax':
            in_rank=len(self.shape(node.inputs[0]))
            if a['axis']%in_rank!=in_rank-1:
                raise Unsupported(f'暂不支持 non-last-axis softmax (axis={a["axis"]}, rank={in_rank})')
            source=self.strip_cast(node.inputs[0]);add=self.original.producer(source)
            mask=None;keep='all'
            if add is not None and add.op=='add' and len(add.inputs)==2:
                candidates=[i for i,v in enumerate(add.inputs) if self.depends_only_on_mask(v)]
                if len(candidates)==1:
                    i=candidates[0];source=add.inputs[1-i]
                    x=self.get(source);s=self.graph.tensors[x.root].shape
                    keep,mask=recognize(self.original,add.inputs[i],self.masks,length=s[-2],keys=s[-1])
            elif add is not None and add.op=='add' and len(add.inputs)==1 and 'const' in add.attrs:
                cval=np.asarray(self.original.weights[add.attrs['const']],dtype=np.float64)
                x_cand=self.get(add.inputs[0])
                if x_cand.score:
                    _,s=self._require_canonical_score(x_cand)
                    L_q,L_k=s[-2],s[-1]
                    bcast=np.broadcast_to(cval,s)
                    tri_keep=np.arange(L_k)[None,:]<=np.arange(L_q)[:,None]
                    if np.all(bcast==0.0):
                        source=add.inputs[0]
                        keep='all'
                    elif np.all(bcast[...,tri_keep]==0.0) and np.all(bcast[...,~tri_keep]<=-1e4):
                        source=add.inputs[0]
                        keep='causal'
                    elif np.any(~np.isfinite(bcast)) or np.any(bcast<=-1e4):
                        raise Unsupported('暂不支持 static softmax mask with all-masked rows or unsupported keep pattern')
            x=self.get(source)
            if not x.score:raise Unsupported('暂不支持 non-attention frontend softmax')
            root,s=self._require_canonical_score(x)
            sm_attrs=dict(axis=-1,keep=keep,mask=mask)
            if a.get('safe'):
                sm_attrs['safe']=True
            out=self.emit(node,'softmax',[root]+([mask] if mask else []),sm_attrs,s)
            result=self.view(out,x.L,x.D,shape,index=x.index.copy(),score=True)
        else:
            raise Unsupported('暂不支持 '+node.op)
        self.cache[name]=result
        return result

    def finish(self, *, last_position=False):
        for name in self.original.outputs:
            view=self.get(name)
            node=self.original.producer(name)
            if view.score:
                self._require_canonical_score(view)
                root,L,D=view.root,view.L,view.D
            else:
                root,L,D=self.materialize(view,node)
            shape=self.shape(name)
            if len(shape)==2 and L==1:
                root=self.emit(node,'flatten',[root],dict(start_dim=1,end_dim=2),(1,D),name=name+'.flat')
            self.graph.outputs.append(root)
        # Scalar score multiplications fold into a Q projection whenever its
        # normalized input is that projection and neither the matmul nor Q is shared.
        removed=set()
        def total_uses(tensor_name):
            return (sum(v==tensor_name for n in self.graph.nodes if n.id not in removed for v in n.inputs)
                    + sum(v==tensor_name for v in self.graph.outputs))
        for node in self.graph.nodes:
            if node.op!='mul' or 'const' not in node.attrs:continue
            producer=self.graph.producer(node.inputs[0])
            c=self.graph.weights[node.attrs['const']]
            if producer is None or producer.op!='matmul' or not producer.attrs['transpose_b'] or not np.all(c==c.flat[0]):continue
            if total_uses(producer.outputs[0])!=1:continue
            scale_val=float(c.flat[0])
            q=self.graph.producer(producer.inputs[0])
            if q is not None and q.op=='linear' and total_uses(q.outputs[0])==1:
                for field in ('weight','bias'):
                    if q.attrs.get(field) is not None:
                        key='u4.scaled.'+q.id+'.'+field
                        self.graph.weights[key]=self.graph.weights[q.attrs[field]]*scale_val
                        q.attrs[field]=key
            else:
                prev_scale=producer.attrs.get('scale')
                producer.attrs['scale']=scale_val if prev_scale is None else prev_scale*scale_val
            for following in self.graph.nodes:
                following.inputs=[producer.outputs[0] if v==node.outputs[0] else v for v in following.inputs]
            self.graph.outputs=[producer.outputs[0] if v==node.outputs[0] else v for v in self.graph.outputs]
            removed.add(node.id)
        self.graph.nodes=[n for n in self.graph.nodes if n.id not in removed]
        if last_position:
            out=self.graph.outputs[0];head=self.graph.producer(out)
            if head is None or head.op!='linear' or self.graph.tensors[head.inputs[0]].shape[:2]!=(1,L):
                raise Unsupported('暂不支持 causal-LM output without a final token linear head')
            sel='sel'
            if sel in self.graph.tensors:raise Unsupported('reserved client selection input already exists')
            self.graph.inputs.append(sel)
            self.graph.tensors[sel]=TensorInfo(sel,(1,L),'mask')
            source=head.inputs[0];dim=self.graph.tensors[source].shape[-1];selected=source+'.last'
            index=self.graph.nodes.index(head)
            self.graph.nodes.insert(index,Node('select_last','select',[source,sel],[selected],{},head.src))
            self.graph.tensors[selected]=TensorInfo(selected,(1,1,dim),'act')
            head.inputs[0]=selected
            self.graph.tensors[out]=TensorInfo(out,(1,1,D),'act')
        live=set(self.graph.outputs)
        for node in reversed(self.graph.nodes):
            if any(out in live for out in node.outputs):
                live.update(node.inputs)
        self.graph.nodes=[n for n in self.graph.nodes if any(out in live for out in n.outputs)]
        used=set(self.graph.inputs)|set(self.graph.outputs)|{v for n in self.graph.nodes for v in n.inputs+n.outputs}
        self.graph.tensors={k:v for k,v in self.graph.tensors.items() if k in used}
        self.graph.intake_stats=dict(getattr(self.original,'intake_stats',{}),
                                     transformer_normalized=True,source_nodes=len(self.original.nodes),
                                     floating_casts='float64 arithmetic; framework float32 rounding is not reproduced')
        return self.graph


def normalize(graph, *, last_position=False, strict=True):
    if (not any(len(graph.tensors[name].shape)==3 for name in graph.inputs)
            and not any(_patch_stem(graph, node) for node in graph.nodes)):
        return graph
    worker=Normalizer(graph)
    try:
        return worker.finish(last_position=last_position)
    except (Unsupported,MaskError) as exc:
        node=worker.active
        diag=dict(op_id=node.id if node else None,lineno=graph.nodes.index(node)+1 if node else 0,
                  source=node.src if node else graph.name,reason=str(exc),severity='error')
        if strict:raise Unsupported(str(diag)) from exc
        graph.lowering_errors=[diag]
        return graph
