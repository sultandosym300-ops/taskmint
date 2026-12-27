"""Scientific exports are presentations of persisted evidence, never new selections."""
import io
import json
from collections import defaultdict
from xml.sax.saxutils import escape

from research.reporting import report_csv

LABELS={'original':'Original','finetune':'Standard fine-tuning','optuna':'Optuna',
        'data_centric':'Data-centric baseline','taskmint2':'TASKMINT 2.0',
        'repair3_cold':'TASKMINT 3.0 without memory','repair3_full':'TASKMINT 3.0 full',
        'specialist':'Specialist baseline'}


def export_report(report,format):
    if format=='json':
        return json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False).encode('utf-8'),'application/json'
    if format=='csv':
        return report_csv(report),'text/csv; charset=utf-8'
    if format!='pdf':
        raise ValueError('Unsupported report format')
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    styles=getSampleStyleSheet()
    styles['BodyText'].fontSize=8.5
    styles['BodyText'].leading=12
    stream=io.BytesIO()
    story=[Paragraph('TASKMINT 3.0 / Repair Scientist',styles['Title']),
           Paragraph('Diagnosis accuracy and repair utility are different outcomes. This report contains measured exploratory evidence, not proof of universal repair intelligence.',styles['BodyText']),Spacer(1,15),
           Paragraph('Frozen protocol',styles['Heading2'])]
    for key,value in report['config'].items():
        story.append(Paragraph('<b>'+escape(key)+'</b>: '+escape(str(value)),styles['BodyText']))
    story.extend([Spacer(1,15),Paragraph('Diagnostic evaluation',styles['Heading2']),
                  Paragraph('Only injected controlled tasks have known defect truth. Natural-data findings are observational hypotheses. Evidence scores are heuristic scores, not calibrated probabilities of a causal diagnosis. Benchmark truth is excluded from planning.',styles['BodyText'])])
    scores=report.get('controlled_diagnostic_scores',{})
    values=[['Injected issue','Cases','Suspected recall','Top-1','Clean false alarms']]
    for score in scores.get('by_issue',[]):
        show=lambda key:'N/A' if score.get(key) is None else f"{score[key]:.3f}"
        values.append([score['injected_issue'],str(score['cases']),show('suspected_recall'),show('top1_accuracy'),show('false_positive_rate')])
    if len(values)>1:
        diagnostic_table=Table([[Paragraph(escape(c),styles['BodyText']) for c in row] for row in values],colWidths=[145,45,100,65,140],repeatRows=1)
        diagnostic_table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#f3f3f4')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,-1),.3,colors.HexColor('#dedee2')),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        story.append(diagnostic_table)
    else:
        story.append(Paragraph('No injected diagnostic truth in this observational dataset study.',styles['BodyText']))
    story.append(Paragraph('Clean is not one of the nine fault hypotheses; false-alarm and abstention rates are the relevant clean-control metrics. Per-seed intervals and raw observations remain in JSON. Very few seeds limit precision.',styles['BodyText']))
    story.extend([PageBreak(),Paragraph('Independent held-out comparison',styles['Heading2']),
                  Paragraph('Lower primary loss is better. Means below pool only the same dataset, model family and metric. Equal ceilings do not imply equal realized compute. Full JSON retains each seed, selected action, control experiment, paired interval, group regression and checkpoint.',styles['BodyText']),Spacer(1,10)])
    groups=defaultdict(list)
    for row in report['rows']:
        groups[(row['dataset'],row.get('family',''),row['metric'],row['method'])].append(row)
    table=[['Dataset / family / metric','Method','n','Test mean','95% seed interval','CPU total s']]
    estimates={(c['dataset'],c['family'],c['method']):c['test_loss'] for c in report.get('comparisons',[])}
    for (dataset,family,metric,method),rows in sorted(groups.items()):
        estimate=estimates.get((dataset,family,method),{})
        bounds='Single seed' if estimate.get('low') is None else f"{estimate['low']:.4g} to {estimate['high']:.4g}"
        label=dataset.replace('_',' ').replace('/',' / ')
        table.append([f'{label} / {family} / {metric}',LABELS.get(method,method),str(len(rows)),
                      f"{sum(r['test_loss'] for r in rows)/len(rows):.5g}",
                      bounds,
                      f"{sum(r['costs']['cpu_seconds'] for r in rows):.4g}"])
    wrapped=[[Paragraph(escape(str(c)),styles['BodyText']) for c in row] for row in table]
    comparison=Table(wrapped,colWidths=[125,140,25,55,105,45],repeatRows=1)
    comparison.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#f3f3f4')),
                                    ('VALIGN',(0,0),(-1,-1),'TOP'),
                                    ('LINEBELOW',(0,0),(-1,-1),.3,colors.HexColor('#dedee2')),
                                    ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
    story.extend([comparison,PageBreak(),Paragraph('Interpretation and limits',styles['Heading2'])])
    for line in report.get('limitations',[]):
        story.append(Paragraph(escape(str(line)),styles['BodyText']))
    story.extend([Spacer(1,14),Paragraph('Provenance and reproduction',styles['Heading2']),
                  Paragraph('Use the companion JSON as the authoritative record: it retains configurations, source fingerprints, partitions, injected defects, numeric checkpoints, actual costs, decisions, retrieved cases and independent proofs. CSV preserves the complete per-arm records. No user Python or pickle was executed.',styles['BodyText'])])
    def footer(canvas,document):
        canvas.setFont('Helvetica',8)
        canvas.setFillColor(colors.HexColor('#64646b'))
        canvas.drawString(42,25,'TASKMINT 3.0 - recorded local research')
        canvas.drawRightString(A4[0]-42,25,str(document.page))
    SimpleDocTemplate(stream,pagesize=A4,leftMargin=40,rightMargin=40,topMargin=38,bottomMargin=40,
                      title='TaskMint 3.0 Scientific Evidence').build(story,onFirstPage=footer,onLaterPages=footer)
    return stream.getvalue(),'application/pdf'
