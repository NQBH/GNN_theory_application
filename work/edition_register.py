"""Build evidence crosswalk from exact frozen texts. UIDs identify occurrences, not proofs."""
from pathlib import Path
import hashlib,csv,zipfile,difflib,re,json,bisect
from collections import Counter,defaultdict
R=Path(__file__).resolve().parents[1];O=R/'record';S=R/'report';A=R/'baseline/referee'
orig=next((R/'baseline/received').rglob('GNN_Theory_Applications_Source_and_Code.zip'))
z=zipfile.ZipFile(orig); ev=list(csv.DictReader((A/'Evidence_Ranges.csv').open()));oldst=list(csv.DictReader((A/'Statement_Register.csv').open()))
owner={'GNN_Complete_Report':'front','introduction':'front','notation':'front','source_notes':'front','framework':'frame','comparison':'frame','quotient_propagation':'frame','logic':'logic','transformers':'logic','generalization':'risk','case_study':'metric','applications':'apps','discussion':'apps','code_appendix':'code'}
def save(fn,fields,rows):
 with (O/fn).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(fields);w.writerows(rows)
def bsha(b):return hashlib.sha256(b).hexdigest()
def locate(fn,l,r):
 if not l:return []
 return [x for x in ev if x['source']==fn and int(x['from_line'])<=r and l<=int(x['to_line'])]
form=[]; statements=[]; lines=[]; claims=[]; routes=[]; patches=[]; fcounts=Counter()
aux=(R/'work/modular/GNN_Complete_Report.aux').read_text()
nums={m[1]:(m[2],m[3]) for m in re.finditer(r'\\newlabel\{([^}]+)\}\{\{([^{}]+)\}\{(\d+)\}',aux)}
mathpat=r'\\begin\{(align\*?|equation\*?|gather\*?|multline\*?)\}.*?\\end\{\1\}|(?<!\\)\\\[.*?\\\]|(?<!\\)\\\(.*?\\\)|(?<!\\)\$(?!\$)(?:\\.|[^$])*?(?<!\\)\$'
for f in (S/(name+'.tex') for name in owner):
 fn=f.name; own=owner[f.stem];raw=f.read_text();old=z.read('report/'+fn).decode(); oldrows=old.splitlines();newrows=raw.splitlines();o2n={};n2o={};status={};change=[]
 for op,a,b,c,d in difflib.SequenceMatcher(None,oldrows,newrows,autojunk=False).get_opcodes():
  for i in range(a,b):o2n[i+1]=[i-a+c+1] if op=='equal' else list(range(c+1,d+1))
  for j in range(c,d):n2o[j+1]=[j-c+a+1] if op=='equal' else list(range(a+1,b+1));status[j+1]=op
  if op!='equal':
   change.append((op,a+1,b,c+1,d));patches.append((fn,op,a+1,b,c+1,d,own+'.md'))
 def info(a,b):
  ls=sorted({j for i in range(a,b+1) for j in n2o.get(i,[])})
  if ls:seen=locate(fn,ls[0],ls[-1])
  else:seen=[]
  rev='edited or new; consult successor assessment' if any(status.get(i)!='equal' for i in range(a,b+1)) else 'same source text; interpret with successor hypotheses'
  return rev, ';'.join(r['evidence_id'] for r in seen),own+'.md'
 for x in [k for k in ev if k['source']==fn]:
  a,b=int(x['from_line']),int(x['to_line']);refs={j for i in range(a,b+1) for j in o2n.get(i,[])}
  edited=any((e!='insert' and a<=y and x0<=b) or (e=='insert' and a<=x0<=b+1) for e,x0,y,c,d in change)
  loc=[min(refs),max(refs)] if refs else ['','']
  routes.append((x['evidence_id'],fn,a,b,x['assessment'],x['reason_and_scope'],*loc,'changed or adjacent insertion' if edited else 'identical lines; check surrounding revision',own+'.md'))
 for i,t in enumerate(newrows,1):
  if f.stem=='GNN_Complete_Report' and i<raw.split(r'\title')[0].count('\n')+1:continue
  lines.append((fn,i,t,*info(i,i)))
 s=re.sub(r'(?<!\\)%[^\n]*',lambda m:' '*len(m[0]),raw)
 if f.stem=='GNN_Complete_Report':
  a=s.index(r'\begin{abstract}');s=re.sub('[^\n]',' ',s[:a])+s[a:];s=s[:s.index(r'\end{abstract}')]
 breaks=[m.start() for m in re.finditer('\n',s)]
 ln=lambda pos:bisect.bisect_left(breaks,pos)+1
 for m in re.finditer(mathpat,s,re.S):
  a,b=ln(m.start()),ln(m.end()-1);v=m[0];k='inline' if v.startswith(('$',r'\(')) else 'display';fcounts[k]+=1
  lab=re.findall(r'\\label\{([^}]+)\}',v);form.append((f'R-M{len(form)+1:04}',fn,a,b,k,';'.join(lab),';'.join(nums[t][0] for t in lab if t in nums),v,*info(a,b)))
 for m in re.finditer(r'\\begin\{(definition|example|theorem|proposition|corollary|lemma|remark|proof)\}(.*?)\\end\{\1\}',s,re.S):
  a,b=ln(m.start()),ln(m.end()-1);v=m[2];tit=re.match(r'\[([^\]]+)\]',v);title=tit[1] if tit else '';la=re.search(r'\\label(?:\[[^\]]+\])?\{([^}]+)\}',v);key=la[1] if la else ''
  ins=[j for ii in range(a,b+1) for j in n2o.get(ii,[])]
  match=[k for k in oldst if k['source']==fn and k['kind']==m[1] and (key and key==k['label'] or title and title==k['heading'] or not title and not key and len(ins)>0 and min(ins)<=int(k['to_line']) and max(ins)>=int(k['from_line']))]
  xid=match[0]['id'] if len(match)==1 else '';nov=match[0]['novelty_assessment'] if len(match)==1 else 'See scoped new proof and metric.md; priority not established.' if key=='prop:fixed-depth-costs' else 'Proof, convention or example; no separate priority claim.'
  if m[1]=='proof':xid=''
  statements.append((fn,a,b,m[1],title,key,*nums.get(key,('','')),xid,nov,m[0],*info(a,b)))
 # Consecutive nonblank prose/source paragraphs serve as secondary access points.
 for m in re.finditer(r'(?:^|\n\s*\n)(\S[^\n]*(?:\n(?!\s*\n)[^\n]+)*)',s):
  a,b=ln(m.start(1)),ln(m.end(1)-1);claims.append((fn,a,b,m[1],*info(a,b)))
save('Formula_Register.csv',['id','successor_file','from_line','to_line','kind','labels','equation_number_if_labelled','exact_tex','change_status','predecessor_evidence_ids','successor_assessment'],form)
save('Statement_and_Proof_Register.csv',['file','from','to','kind','heading','label','number_if_labelled','printed_page_if_labelled','stable_predecessor_id','priority_scope','tex','change_status','predecessor_evidence','assessment'],statements)
save('Source_Line_Register.csv',['file','line','exact_line','change_status','predecessor_evidence','successor_assessment'],lines)
save('Prose_Register.csv',['file','from','to','exact_paragraph','change_status','predecessor_evidence','successor_assessment'],claims)
save('Review_Crosswalk.csv',['prior_id','file','prior_from','prior_to','historical_assessment','historical_reason_not_a_successor_verdict','successor_from','successor_to','textual_correspondence','read_current_record'],routes)
save('Change_Blocks.csv',['file','op','prior_from','prior_to','successor_from','successor_to','assessment'],patches)
bbl=(R/'work/modular/GNN_Complete_Report.bbl').read_text()
keys=re.findall(r'\\bibitem\[.*?\]\{([^{}]+)\}',bbl,re.S);cc=defaultdict(list)
for f in (S/(name+'.tex') for name in owner):
 s=f.read_text()
 for m in re.finditer(r'\\cite\w*\*?(?:\[[^\]]*\])*\{([^{}]+)\}',s):
  for k in m[1].split(','):cc[k.strip()].append(f.name+':'+str(s[:m.start()].count('\n')+1))
assert set(keys)==set(cc),(set(keys)-set(cc),set(cc)-set(keys))
save('Citation_Register.csv',['printed_order','key','all_modular_source_citations'],[(i,k,'; '.join(cc[k])) for i,k in enumerate(keys,1)])
data={'formulas':len(form),'types':dict(fcounts),'statement_and_proof_types':dict(Counter(x[3] for x in statements)),'source_lines':len(lines),'prose_units':len(claims),'review_ranges_routed':len(routes),'old_false_or_qualified_ranges':sum(x[4] in ('qualified','false') for x in routes),'bibliography_items':len(keys),'citation_key_occurrences':sum(map(len,cc.values())),'textual_change_blocks':len(patches)}
(O/'COVERAGE.json').write_text(json.dumps(data,indent=2));print(data)
