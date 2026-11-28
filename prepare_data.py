import pandas as pd

df = pd.read_csv('loan_prediction.csv').drop(columns='Loan_ID')

# missing values (same as Week 4)
for col in ['Gender', 'Married', 'Dependents', 'Self_Employed',
            'Credit_History', 'Loan_Amount_Term']:
    df[col] = df[col].fillna(df[col].mode()[0])
df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())

# text -> numbers
df['Dependents'] = df['Dependents'].replace('3+', '3').astype(int)
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})
df['Married'] = df['Married'].map({'Yes': 1, 'No': 0})
df['Education'] = df['Education'].map({'Graduate': 1, 'Not Graduate': 0})
df['Self_Employed'] = df['Self_Employed'].map({'Yes': 1, 'No': 0})
df = pd.get_dummies(df, columns=['Property_Area'], drop_first=True, dtype=int)

# target: 1 = approved, 0 = rejected (same as Week 3 / 4 / 6)
df['Loan_Status'] = df['Loan_Status'].map({'Y': 1, 'N': 0})

print(df.shape, '| missing:', df.isnull().sum().sum())
df.to_csv('data.csv', index=False)
print('Saved data.csv')
