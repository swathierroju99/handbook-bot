import csv
from openpyxl import load_workbook
r = list(csv.DictReader(open('results/answers.csv', encoding='utf-8-sig')))
q = list(csv.DictReader(open('questions.csv', encoding='utf-8-sig')))
w = load_workbook('../chatbot-record.xlsx')
s = w['Questions']
for i, x in enumerate(r):
    s.cell(4+i, 2).value = x['question']
    s.cell(4+i, 3).value = x['covered']
    s.cell(4+i, 4).value = q[i]['expected_answer']
    s.cell(4+i, 5).value = x['expected_section']
    s.cell(4+i, 6).value = x['answer']
    s.cell(4+i, 7).value = x['sections_found']
    s.cell(4+i, 8).value = x['sections_named']
    s.cell(4+i, 9).value = x['behaviour']
w.save('../chatbot-record.xlsx')
print('done', len(r))