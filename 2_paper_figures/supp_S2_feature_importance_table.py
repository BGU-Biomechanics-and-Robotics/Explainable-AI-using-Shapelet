"""S2 Table: importance of the 12 shapelets in the three classifiers.

"Top 4" counts the partitions (of five) in which the shapelet was among the four most important features of that
classifier; a shapelet with zero importance is never counted. Importances are averaged over the five partitions.
Reads outputs/tables/feature_importance_per_partition.xlsx. Writes outputs/tables/S2_Table_feature_importance.xlsx.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from swimlib.config import TABLES_DIR, FEATURE_LABELS, DETAIL_SHAPELETS

imp = pd.read_excel(TABLES_DIR / 'feature_importance_per_partition.xlsx', index_col=[0, 1])
classifiers = list(dict.fromkeys(imp.index.get_level_values('classifier')))
short = {'Random Forest': 'RF', 'XGBoost': 'XGB', 'Decision Tree': 'DT'}

top4 = pd.DataFrame(0, index=imp.columns, columns=classifiers)
for (partition, clf), row in imp.iterrows():
    for feature in row[row > 0].sort_values(ascending=False).index[:4]:
        top4.loc[feature, clf] += 1
mean = imp.groupby(level='classifier', sort=False).mean().T

table = pd.DataFrame(index=imp.columns)
for clf in classifiers:
    table[f'Top 4: {short[clf]} (of 5)'] = top4[clf]
table['Top 4: all (of 15)'] = top4.sum(axis=1)
for clf in classifiers:
    table[f'Mean importance: {short[clf]}'] = mean[clf]
table['Mean importance: all classifiers'] = mean.mean(axis=1)
table['Analyzed in detail'] = ['Yes' if f in DETAIL_SHAPELETS.values() else 'No' for f in table.index]
table = table.sort_values('Mean importance: all classifiers', ascending=False)
table.index = [FEATURE_LABELS[f] for f in table.index]
table.index.name = 'Shapelet'
table.round(3).to_excel(TABLES_DIR / 'S2_Table_feature_importance.xlsx')
print(table.round(3).to_string())
