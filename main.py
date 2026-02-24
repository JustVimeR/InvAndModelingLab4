import pandas as pd
import numpy as np
import dash
from dash import dcc, html, Input, Output, dash_table
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

use_cols = [
    'loan_amnt', 'term', 'int_rate', 'grade', 'emp_length',
    'home_ownership', 'annual_inc', 'verification_status',
    'loan_status', 'dti', 'fico_range_low'
]

def load_and_clean_data(file_path):
    try:
        df = pd.read_csv(file_path, usecols=use_cols, low_memory=False, nrows=100000)
        df = df[df['loan_status'].isin(['Fully Paid', 'Charged Off'])]
        df['target'] = df['loan_status'].map({'Fully Paid': 1, 'Charged Off': 0})
        df['term'] = df['term'].apply(lambda x: int(x.split()[0]) if pd.notnull(x) else 36)
        df['annual_inc'] = df['annual_inc'].fillna(df['annual_inc'].median())
        df['dti'] = df['dti'].fillna(df['dti'].median())

        le = LabelEncoder()
        categorical_cols = ['grade', 'home_ownership', 'verification_status', 'emp_length']
        for col in categorical_cols:
            df[col] = le.fit_transform(df[col].astype(str))
        return df
    except FileNotFoundError:
        print("Файл не знайдено. Створюємо фіктивні дані...")
        dummy_df = pd.DataFrame(np.random.rand(2000, 11), columns=use_cols[:-1] + ['target'])
        dummy_df['target'] = np.random.choice([0, 1], 2000)
        dummy_df['loan_status'] = dummy_df['target'].map({1: 'Fully Paid', 0: 'Charged Off'})
        return dummy_df

df_clean = load_and_clean_data('accepted_2007_to_2018Q4.csv')

X = df_clean.drop(['loan_status', 'target'], axis=1)
y = df_clean['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
model.fit(X_train, y_train)

y_pred_prob = model.predict_proba(X_test)[:, 1]

results_df = X_test.copy()
results_df['Реальний статус'] = y_test.map({1: 'Повернено', 0: 'Дефолт'})
results_df['Ймовірність повернення'] = np.round(y_pred_prob, 3)
results_df['Рішення моделі'] = np.where(y_pred_prob > 0.5, 'Схвалити ✅', 'Відмовити ❌')


app = dash.Dash(__name__)

app.layout = html.Div(style={'padding': '30px', 'fontFamily': 'Arial', 'backgroundColor': '#f4f7f6'}, children=[
    html.H1("Моніторинг кредитних ризиків: Прогнозування повернення боргу",
            style={'textAlign': 'center', 'color': '#2c3e50'}),
    html.P("Лабораторна робота №4 | На основі датасету Lending Club", style={'textAlign': 'center', 'color': '#7f8c8d'}),

    html.Hr(),

    html.Div(style={'display': 'flex', 'gap': '20px'}, children=[
        html.Div(style={'flex': '1', 'backgroundColor': 'white', 'padding': '20px', 'borderRadius': '10px', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'}, children=[
            html.H3("Розподіл цільової змінної"),
            dcc.Graph(figure=px.pie(df_clean, names='target', title="Частка повернених (1) та дефолтів (0)",
                                    color_discrete_sequence=['#2ecc71', '#e74c3c']))
        ]),
        html.Div(style={'flex': '1', 'backgroundColor': 'white', 'padding': '20px', 'borderRadius': '10px', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'}, children=[
            html.H3("Якість моделі (ROC-AUC)"),
            dcc.Graph(id='roc-graph')
        ])
    ]),

    html.Div(style={'display': 'flex', 'gap': '20px', 'marginTop': '30px'}, children=[
        html.Div(style={'flex': '1', 'backgroundColor': 'white', 'padding': '20px', 'borderRadius': '10px', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'}, children=[
            html.H3("Важливість факторів впливу"),
            dcc.Graph(id='importance-graph')
        ]),
        html.Div(style={'flex': '1', 'backgroundColor': 'white', 'padding': '20px', 'borderRadius': '10px', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'}, children=[
            html.H3("Прогнозування: Розподіл ймовірностей"),
            dcc.Graph(id='prob-dist-graph')
        ])
    ]),

    html.Div(style={'marginTop': '30px', 'backgroundColor': 'white', 'padding': '20px', 'borderRadius': '10px', 'boxShadow': '0 4px 6px rgba(0,0,0,0.1)'}, children=[
        html.H3("Індивідуальні прогнози для клієнтів (Тестова вибірка)"),
        dash_table.DataTable(
            data=results_df.head(15).to_dict('records'),
            columns=[{"name": i, "id": i} for i in ['loan_amnt', 'annual_inc', 'int_rate', 'Реальний статус', 'Ймовірність повернення', 'Рішення моделі']],
            style_table={'overflowX': 'auto'},
            style_cell={'textAlign': 'center', 'padding': '10px'},
            style_header={'backgroundColor': '#2c3e50', 'color': 'white', 'fontWeight': 'bold'},
            style_data_conditional=[
                {'if': {'filter_query': '{Рішення моделі} contains "Відмовити"'}, 'color': '#e74c3c', 'fontWeight': 'bold'},
                {'if': {'filter_query': '{Рішення моделі} contains "Схвалити"'}, 'color': '#2ecc71', 'fontWeight': 'bold'}
            ]
        )
    ])
])

@app.callback(
    [Output('roc-graph', 'figure'),
     Output('importance-graph', 'figure'),
     Output('prob-dist-graph', 'figure')],
    [Input('roc-graph', 'id')]
)
def update_all_graphs(_):

    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    fig_roc = px.area(x=fpr, y=tpr, title=f'ROC Curve (AUC = {roc_auc:.4f})',
                      labels={'x': 'False Positive Rate', 'y': 'True Positive Rate'}, height=350)
    fig_roc.add_shape(type='line', line=dict(dash='dash'), x0=0, x1=1, y0=0, y1=1)

    importances = model.feature_importances_
    feat_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances}).sort_values(by='Importance', ascending=True)
    fig_imp = px.bar(feat_df, x='Importance', y='Feature', orientation='h', title="Фактори впливу")

    fig_prob = px.histogram(x=y_pred_prob, nbins=50, title="Частота прогнозів за ймовірністю",
                            labels={'x': 'Ймовірність повернення (0 до 1)', 'y': 'Кількість клієнтів'},
                            color_discrete_sequence=['#3498db'])

    return fig_roc, fig_imp, fig_prob

if __name__ == '__main__':
    app.run(debug=True)