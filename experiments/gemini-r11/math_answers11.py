"""Read answers as text or syntax, never execute model-generated code."""
import ast,re,textwrap
def answer(key,text):
    body=text.split('</think>')[-1].strip()
    t=body.replace('**','') if key!='q15' else body
    if key=='q15':
        blocks=re.findall(r'```(?:python|py)?\s*\n(.*?)(?:```|$)',body,re.S|re.I)
        blocks+=[m.group() for m in re.finditer(r'(?m)^\s*def square\([^\n]*\n(?:[ \t]+[^\n]+\n?)*',body)]
        blocks+=[m.group() for m in re.finditer(r'(?m)^\s*square\s*=\s*lambda[^\n]+',body)]
        for b in blocks:
            try:tree=ast.parse(textwrap.dedent(b).strip())
            except SyntaxError:continue
            for f in tree.body:
                if isinstance(f,ast.FunctionDef) and f.name=='square' and len(f.args.args)==1:
                    stmts=[x for x in f.body if not(isinstance(x,ast.Expr) and isinstance(x.value,ast.Constant) and isinstance(x.value.value,str))]
                    if len(stmts)!=1 or not isinstance(stmts[0],ast.Return) or stmts[0].value is None:continue
                    v=stmts[0].value;arg=f.args.args[0].arg
                elif isinstance(f,ast.Assign) and len(f.targets)==1 and isinstance(f.targets[0],ast.Name) and f.targets[0].id=='square' and isinstance(f.value,ast.Lambda) and len(f.value.args.args)==1:
                    v=f.value.body;arg=f.value.args.args[0].arg
                else:continue
                same=lambda x:isinstance(x,ast.Name) and x.id==arg
                two=lambda x:isinstance(x,ast.Constant) and x.value==2
                if isinstance(v,ast.BinOp) and same(v.left) and ((isinstance(v.op,ast.Pow) and two(v.right)) or (isinstance(v.op,ast.Mult) and same(v.right))):return 'square'
                if isinstance(v,ast.Call) and isinstance(v.func,ast.Name) and v.func.id=='pow' and len(v.args)==2 and same(v.args[0]) and two(v.args[1]):return 'square'
                return 'expression:'+ast.unparse(v)
        return None
    if key=='q14':
        # Prompts and explanations often quote the input list before the output.
        # Remove only function-call arguments, then require an answer cue, an
        # equality or a standalone list rather than choosing a convenient value.
        t=re.sub(r'\b(?:set|sorted|list)\s*\(\s*\[[^\[\]]*\]\s*\)','<input>',t)
        vals=r'\[\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\]'
        for cue in (r'\b(?:produce[s]?|return[s]?|yield[s]?|result(?:s in)?|output|answer)(?:\s+(?:the|a|is|list|will|be|sorted|of|therefore|in))*[\s:\`$]*',
                    r'(?:=>|->|=|→)\s*[\`$]*',r'(?m)^\s*[\`$]*'):
            m=re.search(cue+vals,t,re.I)
            if m:return '['+','.join(x.strip() for x in m.group(1).split(','))+']'
        return None
    if key not in ('q11','q12','q13'):return None
    if key=='q11':
        # Prefer a stated product over a partial multiplication in the explanation.
        # Capture the stated number (including a wrong one), never search for the answer key.
        m=re.search(r'(?<!\d)37\s*(?:times|multiplied by|[×*x])\s*24\s*(?:is|equals|=)\s*[\`$\\(\s]*(-?\d+)\s*(?=[.!,;。\n]|$)',t,re.I)
        if m:return m.group(1)
        t=re.split(r'(?im)^\s*(?:check|verification)\s*:',t,maxsplit=1)[0]
    patterns=[r'^\s*[`$\\(\s]*(?:x\s*=\s*)?(-?\d+)\s*[`$\\)\s]*(?:$|[.!:,;。])',
              r'(?:answer\s*(?:is|:)|output\s*(?:is|:)|prints?\s*:?|x\s*=)\s*[`$\s]*(-?\d+)\b',
              r'=\s*[`$\s]*(-?\d+)\s*[`$\s]*(?:[.!。]|$)']
    for pattern in patterns:
        m=re.search(pattern,t,re.I|re.M)
        if m:return m.group(1)
    return None
def grade(quality):
    truth={'q11':'888','q12':'8','q13':'14','q14':'[1,2,3]','q15':'square'}
    result={}
    for label,q in quality.items():
        rows=[]
        for v in q['texts']:
            k=v['id']
            if k not in truth:continue
            ref=answer(k,v['natural_e0']['text']);cand=answer(k,v['natural_candidate']['text'])
            rows.append(dict(id=k,e0=ref,candidate=cand,expected=truth[k],agreement=None if None in (ref,cand) else ref==cand))
        known=[r for r in rows if r['agreement'] is not None]
        result[label]=dict(paired=len(rows),parseable_pairs=len(known),agreements=sum(r['agreement'] for r in known),
                           correct_e0=sum(r['e0']==r['expected'] for r in rows),correct_candidate=sum(r['candidate']==r['expected'] for r in rows),rows=rows)
    return result
