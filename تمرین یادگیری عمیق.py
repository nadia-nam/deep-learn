
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
# فقط این رو اجرا کن
import pandas as pd
import shutil
import os

source = r'C:\Users\Nikyar\Documents\data.csv'
destination = 'data.csv'

shutil.copy(source, destination)
print(f"✅ فایل کپی شد به: {os.path.abspath(destination)}")

df = pd.read_csv('data.csv')
    
# ۱. داده
df = pd.read_csv('data.csv').drop(columns=['id', 'Unnamed: 32'], errors='ignore')
df['diagnosis'] = df['diagnosis'].map({'M':1, 'B':0})

# ۲. نرمال
X = (df.drop('diagnosis', axis=1) - df.drop('diagnosis', axis=1).mean()) / df.drop('diagnosis', axis=1).std()
y = df['diagnosis']

# ۳. تقسیم
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ۴. آموزش
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ۵. ارزیابی
accuracy = model.score(X_test, y_test) * 100
print(f"🎯 دقت مدل: {accuracy:.2f}%")

# ۶. ذخیره
model_data = {
    'model': model,
    'mean': X.mean(),
    'std': X.std(),
    'features': X.columns.tolist(),
    'accuracy': accuracy
}
joblib.dump(model_data, 'breast_cancer_model.pkl')
print("✅ مدل با موفقیت ذخیره شد!")

# ۷. تست بارگذاری
loaded = joblib.load('breast_cancer_model.pkl')
print(f"📊 مدل بارگذاری شد - دقت: {loaded['accuracy']:.2f}%")