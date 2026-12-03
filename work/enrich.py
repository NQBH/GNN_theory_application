from pathlib import Path
import csv, re, json,difflib,zipfile
from collections import defaultdict
import fitz
R=Path(__file__).resolve().parents[1];O=R/'record';A=R/'baseline/referee'
def read(p):return list(csv.DictReader(p.open()))
def write(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
prior={x['evidence_id']:x for x in read(A/'Evidence_Ranges.csv')}
orig=defaultdict(list)
for x in read(A/'Formula_Register.csv'):orig[(x['source'],x['exact_TeX'])].append(x)
rr=read(O/'Review_Crosswalk.csv')
detail={'risk-062':'Hilbert hypothesis supplied at the subsection opening; algebra unchanged.','risk-064':'Preprint version resolved by arXiv submission history. See risk.md.','logic-021':'Full relational atomic type supplied before the equation.','logic-100':'Masked real softmax over specified admissible token pairs; shape of real scores alone is unchanged.','frame-099':'Reconciled in §5.6 and Appendix C; no change to correct incidence operators.','code-003':'Count word operations and input scanning separately in Appendix B; native input lengths bounded per token.','metric-043':'Original half-gap conditional on actual equal representations retained; no operational transfer.','risk-038':'Exact finite-panel risks independently recalculated; loss models not interchanged.','root-015':'General surveys used for coverage only; no primary theorem imported here.','root-016':'Gao opening classification checked against authors’ text; see front.md/apps.md.','logic-016':'Historical attributions remain source-limited as stated in logic.md; no new full source certification.','logic-040':'Kept limited to the cited abstract, not an independently checked round-bound proof.'}
for x in rr:
 k=x['prior_id']; x['disposition_scope']=detail.get(k,'See chapter revision record for the actual repair or scope qualification; the historical verdict is not the release verdict.' if x['historical_assessment'] in ('false','qualified') else 'Prior evidence retained only to its stated extent. Consult the revision record for any changed context.')
write(O/'Review_Crosswalk.csv',rr)
def current_note(z):
 f=z['successor_file'];l=int(z['from_line']);v=z['exact_tex']; ids=z['predecessor_evidence_ids'].split(';')
 if f=='comparison.tex' and ('n^k' in v or 'binom nk' in v):return 'State count, not a characterization of refinement or cost.'
 if f=='framework.tex' and r'\tilde w_a/\sqrt' in v:return 'Weighted arc coefficient; checked by the hand computation and Python weighted/parallel fixtures.'
 if f=='case_study.tex' and (115<=l<=138):return 'Fixed finite depth and bounded radius; proof and two-node nonuniformity checked in metric.md and independent_transport.md.'
 if f=='generalization.tex' and 392<=l<=406:return 'Fixed partition before the uniform split; proof or explicit counterexample in risk.md and independent_transduction.md.'
 if f=='GNN_Complete_Report.tex' and ('0.02278' in v or '0.515' in v):return 'Full-panel class-constant minimum reproduced in apps_esol_three_losses.json.'
 if f=='code_appendix.tex' and ('10^{-16}' in v or '1,564' in v):return 'Absolute, ordinary relative, scaled or raw-bit statistic; see code_run.txt for the measured fixture.'
 if f=='generalization.tex' and ('bary' in v or r'\sum_is_iz_i' in v):return 'Squared inner-product norm; original identity remains valid under explicit Hilbert-domain restriction.'
 if 'logic-021' in ids:return 'Relational comparison uses full ordered atomic types for input relations (including repeated indices).'
 if 'logic-100' in ids:return 'Finite structural bias; admissibility is a separate, covariant domain in the successor.'
 if any(k in detail for k in ids):return ' '.join(detail[k] for k in ids if k in detail)
 return ''
formula=read(O/'Formula_Register.csv')
for x in formula:
 ids=x['predecessor_evidence_ids'].split(';');can=[o['id'] for o in orig[(x['successor_file'],x['exact_tex'])] if set(o['evidence_ids'].split('; '))&set(ids)]
 x['prior_identical_expression_candidates']=';'.join(can);x['individual_current_scope']=current_note(x)
 x['basis']= 'revised or new context; adjudication in '+x['successor_assessment'] if x['change_status'].startswith('edited') else 'unchanged occurrence; predecessor range basis: '+', '.join(dict.fromkeys(prior[k]['assessment'] for k in ids if k in prior))+'; read successor qualifications'
write(O/'Formula_Register.csv',formula)
s=read(O/'Statement_and_Proof_Register.csv');old={v['id']:v for v in read(A/'Statement_Register.csv')}
d=fitz.open(R/'delivery/GNN_Theory_and_Applications.pdf')
for t in s:
 if t['heading']=='Counting two-step walks with one head':
  t['stable_predecessor_id']='T-033';t['priority_scope']='Worked example with explicit directed-walk semantics; not a priority claim.'
 key=t['stable_predecessor_id']
 n=t['number_if_labelled'] or (old[key]['printed_number'] if key else '')
 if n and not t['number_if_labelled'] and n.startswith('13.') and int(n[3:])>=5:n='13.'+str(int(n[3:])+1)
 if n:
  pat=re.compile('^'+t['kind'].title()+r'\s+'+re.escape(n)+r'(?:\s*\(|\. )',re.M)
  pp=[i for i,p in enumerate(d,1) if pat.search(p.get_text())]
  assert pp,(t['heading'],n); t['printed_start_page']=str(pp[0]);t['printed_number']=n
 else:t['printed_start_page']=t['printed_number']=''
 if t['kind']!='proof' and not n:print('nonproof not numbered',t['heading'])
write(O/'Statement_and_Proof_Register.csv',s)
