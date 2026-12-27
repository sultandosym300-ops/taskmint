"""Portable scientific exports from recorded results, without recomputation."""
import csv
import io
import json
from xml.sax.saxutils import escape

LABELS = {'original': 'Original', 'finetune': 'Standard fine-tuning', 'optuna': 'Optuna TPE',
          'taskmint_cold': 'TASKMINT without memory', 'taskmint_full': 'TASKMINT full',
          'taskmint_no_targeting': 'TASKMINT without targeting', 'taskmint_explore': 'TASKMINT exploration variant'}


def report_csv(report):
    stream = io.StringIO(newline='')
    rows = report['rows']
    keys = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(stream, fieldnames=keys)
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value, ensure_ascii=False, allow_nan=False) if isinstance(value, (dict, list)) else value
                         for key, value in row.items()})
    return stream.getvalue().encode('utf-8-sig')


def report_pdf(report):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    stream = io.BytesIO()
    styles = getSampleStyleSheet()
    styles['BodyText'].fontSize = 9
    styles['BodyText'].leading = 13
    story = [Paragraph('TASKMINT / Research Benchmark', styles['Title']),
             Paragraph('Measured results. Exploratory evidence, not a proof of universal superiority.', styles['BodyText']),
             Spacer(1, 15), Paragraph('Frozen configuration', styles['Heading2'])]
    for key, value in report['config'].items():
        story.append(Paragraph(f'<b>{escape(key)}</b>: {escape(str(value))}', styles['BodyText']))
    story.extend([Spacer(1, 12), Paragraph('Final held-out evaluation', styles['Heading2']),
                  Paragraph('Lower primary loss is better. CPU and wall costs include method selection overhead; common setup and donor history are reported separately in JSON. Test data is excluded from trial selection.', styles['BodyText'])])
    data = [['Dataset / seed', 'Method', 'Test loss', 'Validation']]
    for row in report['rows']:
        data.append([f"{row.get('dataset', '?')} / {row.get('seed', '?')}",
                     LABELS.get(row['method'], row['method']),
                     f"{row['test_loss']:.5g}" if row.get('test_loss') is not None else 'Unavailable',
                     f"{row['validation_loss']:.5g}" if row.get('validation_loss') is not None else 'Unavailable'])
    table = Table([[Paragraph(escape(str(cell)), styles['BodyText']) for cell in row] for row in data],
                  colWidths=[118, 184, 94, 94], repeatRows=1)
    table.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f3f3f4')),
                               ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                               ('LINEBELOW', (0, 0), (-1, -1), .3, colors.HexColor('#dedee2')),
                               ('TOPPADDING', (0, 0), (-1, -1), 7), ('BOTTOMPADDING', (0, 0), (-1, -1), 7)]))
    story.extend([Spacer(1, 10), table, PageBreak(), Paragraph('Comparisons and uncertainty', styles['Heading2'])])
    comparisons = report.get('comparisons', [])
    if isinstance(comparisons, dict):
        comparisons = [comparisons]
    summary = [['Dataset / method', 'Mean loss', '95% seed interval', 'Gain vs Optuna']]
    for comparison in comparisons:
        estimate = comparison.get('test_loss', {})
        contrast = comparison.get('contrasts', {}).get('optuna', {})
        interval = ('Single seed' if estimate.get('low') is None else
                    f"{estimate['low']:.4g} to {estimate['high']:.4g}")
        gain = ('Reference' if not contrast else f"{contrast['mean']:.4g}")
        summary.append([comparison.get('dataset', '') + ' / ' + LABELS.get(comparison.get('method'), comparison.get('method', '')),
                        f"{estimate.get('mean', 0):.5g}", interval, gain])
    summary_table = Table([[Paragraph(escape(str(cell)), styles['BodyText']) for cell in row] for row in summary],
                          colWidths=[220, 70, 115, 85], repeatRows=1)
    summary_table.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f3f3f4')),
                                      ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                                      ('LINEBELOW', (0, 0), (-1, -1), .3, colors.HexColor('#dedee2')),
                                      ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6)]))
    story.extend([Paragraph('Positive gain means lower loss than Optuna. An interval including zero does not establish an advantage. Seed intervals reuse overlapping observations and do not establish general superiority. Memory benefit requires a measured difference from cold start. See full JSON for paired contrast bounds, individual costs and group checks.', styles['BodyText']), Spacer(1, 10), summary_table])
    story.extend([PageBreak(), Paragraph('Limitations', styles['Heading2'])])
    for limitation in report.get('limitations', []):
        story.append(Paragraph(escape(str(limitation)), styles['BodyText']))
    story.extend([Spacer(1, 10), Paragraph('Reproduction', styles['Heading2']),
                  Paragraph('Use the accompanying full JSON and CSV. Configuration, dataset fingerprints, software versions, individual trials, costs and memory provenance are retained there. Repeated splits of the same small dataset are dependent; intervals over seeds are descriptive.', styles['BodyText'])])

    def footer(canvas, document):
        canvas.setFont('Helvetica', 8)
        canvas.setFillColor(colors.HexColor('#6e6e73'))
        canvas.drawString(42, 26, 'TASKMINT - local CPU research')
        canvas.drawRightString(A4[0] - 42, 26, str(document.page))

    SimpleDocTemplate(stream, pagesize=A4, rightMargin=42, leftMargin=42,
                      topMargin=40, bottomMargin=42, title='TaskMint Research Benchmark').build(story, onFirstPage=footer, onLaterPages=footer)
    return stream.getvalue()


def export_report(report, format):
    if format == 'json':
        return json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False).encode('utf-8'), 'application/json'
    if format == 'csv':
        return report_csv(report), 'text/csv; charset=utf-8'
    if format == 'pdf':
        return report_pdf(report), 'application/pdf'
    raise ValueError('Unsupported report format')
