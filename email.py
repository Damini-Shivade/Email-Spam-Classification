from sklearn.preprocessing import  LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import pandas as pd

df = pd.read_csv('email.csv')

print(f'Missing Values : {df.isnull().sum()}')
print(f'Percentage : {(df.isnull().mean())*100}')

label = LabelEncoder()

df['Spam_Encoded'] = label.fit_transform(df['Category'])

print(label.classes_)

tTon = TfidfVectorizer()

X = df['Message']
y = df['Spam_Encoded']

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

x_train = tTon.fit_transform(x_train)
x_test = tTon.transform(x_test)

model = LogisticRegression()

model.fit(x_train, y_train)

prediction = model.predict(x_test)


for p in prediction:
    if p == 1:
       print('Spam')
    else:
       print('Not Spam')

