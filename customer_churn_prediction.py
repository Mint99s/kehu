import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE
import lightgbm as lgb
import warnings
import os

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class CustomerChurnPrediction:
    def __init__(self, data_path=None):
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.models = {}
        self.results = {}
        self.feature_names = None
        
    def load_data(self):
        print("="*60)
        print("步骤1: 加载数据")
        print("="*60)
        
        if self.data_path and os.path.exists(self.data_path):
            self.df = pd.read_csv(self.data_path)
            print(f"从本地文件加载数据: {self.data_path}")
        else:
            url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
            print(f"从URL下载数据: {url}")
            self.df = pd.read_csv(url)
            self.df.to_csv('telco_customer_churn.csv', index=False)
            print("数据已保存到本地: telco_customer_churn.csv")
        
        print(f"\n数据集形状: {self.df.shape}")
        print(f"\n前5行数据:")
        print(self.df.head())
        print(f"\n数据信息:")
        print(self.df.info())
        print(f"\n描述性统计:")
        print(self.df.describe())
        print(f"\n缺失值统计:")
        print(self.df.isnull().sum())
        
        return self
    
    def exploratory_data_analysis(self):
        print("\n" + "="*60)
        print("步骤2: 探索性数据分析 (EDA)")
        print("="*60)
        
        self.df['TotalCharges'] = pd.to_numeric(self.df['TotalCharges'], errors='coerce')
        
        print(f"\n客户流失比例:")
        churn_counts = self.df['Churn'].value_counts()
        churn_percent = self.df['Churn'].value_counts(normalize=True) * 100
        print(pd.DataFrame({'计数': churn_counts, '百分比(%)': churn_percent.round(2)}))
        
        print(f"\n数值型特征分布:")
        numeric_cols = self.df.select_dtypes(include=['int64', 'float64']).columns
        for col in numeric_cols:
            if col != 'customerID':
                print(f"\n{col}:")
                print(f"  均值: {self.df[col].mean():.2f}")
                print(f"  中位数: {self.df[col].median():.2f}")
                print(f"  标准差: {self.df[col].std():.2f}")
                print(f"  最小值: {self.df[col].min():.2f}")
                print(f"  最大值: {self.df[col].max():.2f}")
        
        print(f"\n分类特征与流失关系:")
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if col not in ['customerID', 'Churn']:
                print(f"\n{col} 与流失的关系:")
                cross_tab = pd.crosstab(self.df[col], self.df['Churn'], normalize='index') * 100
                print(cross_tab.round(2))
        
        plt.figure(figsize=(10, 6))
        self.df['Churn'].value_counts().plot(kind='bar', color=['#1f77b4', '#ff7f0e'])
        plt.title('客户流失分布')
        plt.xlabel('是否流失')
        plt.ylabel('客户数量')
        plt.savefig('churn_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        plt.figure(figsize=(12, 8))
        corr = self.df[numeric_cols].corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
        plt.title('数值特征相关性热力图')
        plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return self
    
    def data_preprocessing(self):
        print("\n" + "="*60)
        print("步骤3: 数据预处理")
        print("="*60)
        
        self.df['TotalCharges'] = self.df['TotalCharges'].fillna(self.df['TotalCharges'].median())
        
        self.df = self.df.drop('customerID', axis=1)
        
        binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 
                       'PaperlessBilling', 'Churn']
        
        for col in binary_cols:
            le = LabelEncoder()
            self.df[col] = le.fit_transform(self.df[col])
            self.label_encoders[col] = le
        
        multi_class_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 
                           'OnlineBackup', 'DeviceProtection', 'TechSupport',
                           'StreamingTV', 'StreamingMovies', 'Contract', 
                           'PaymentMethod']
        
        self.df = pd.get_dummies(self.df, columns=multi_class_cols, drop_first=True)
        
        print(f"\n处理后的数据形状: {self.df.shape}")
        print(f"\n处理后的列名:")
        print(self.df.columns.tolist())
        
        self.feature_names = [col for col in self.df.columns if col != 'Churn']
        
        return self
    
    def split_data(self, test_size=0.2, random_state=42):
        print("\n" + "="*60)
        print("步骤4: 划分训练集和测试集")
        print("="*60)
        
        X = self.df.drop('Churn', axis=1)
        y = self.df['Churn']
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\n训练集形状: {self.X_train.shape}")
        print(f"测试集形状: {self.X_test.shape}")
        
        print(f"\n训练集流失比例: {self.y_train.mean():.2%}")
        print(f"测试集流失比例: {self.y_test.mean():.2%}")
        
        numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
        self.X_train[numeric_features] = self.scaler.fit_transform(
            self.X_train[numeric_features]
        )
        self.X_test[numeric_features] = self.scaler.transform(
            self.X_test[numeric_features]
        )
        
        print(f"\n数值特征已标准化")
        
        print("\n处理数据不平衡问题...")
        smote = SMOTE(random_state=random_state)
        self.X_train, self.y_train = smote.fit_resample(self.X_train, self.y_train)
        print(f"SMOTE处理后训练集形状: {self.X_train.shape}")
        print(f"SMOTE处理后训练集流失比例: {self.y_train.mean():.2%}")
        
        return self
    
    def train_logistic_regression(self):
        print("\n" + "="*60)
        print("步骤5: 训练逻辑回归模型")
        print("="*60)
        
        lr = LogisticRegression(random_state=42, max_iter=1000)
        
        param_dist = {
            'C': [0.01, 0.1, 1, 10],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga']
        }
        
        print("\n进行随机搜索调参...")
        random_search = RandomizedSearchCV(
            estimator=lr,
            param_distributions=param_dist,
            n_iter=10,
            cv=3,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1,
            random_state=42
        )
        
        random_search.fit(self.X_train, self.y_train)
        
        print(f"\n最佳参数: {random_search.best_params_}")
        print(f"最佳交叉验证AUC: {random_search.best_score_:.4f}")
        
        self.models['logistic_regression'] = random_search.best_estimator_
        
        return self
    
    def train_random_forest(self):
        print("\n" + "="*60)
        print("步骤6: 训练随机森林模型")
        print("="*60)
        
        rf = RandomForestClassifier(random_state=42)
        
        param_dist = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2],
            'max_features': ['sqrt', 'log2']
        }
        
        print("\n进行随机搜索调参...")
        random_search = RandomizedSearchCV(
            estimator=rf,
            param_distributions=param_dist,
            n_iter=15,
            cv=3,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1,
            random_state=42
        )
        
        random_search.fit(self.X_train, self.y_train)
        
        print(f"\n最佳参数: {random_search.best_params_}")
        print(f"最佳交叉验证AUC: {random_search.best_score_:.4f}")
        
        self.models['random_forest'] = random_search.best_estimator_
        
        return self
    
    def train_lightgbm(self):
        print("\n" + "="*60)
        print("步骤7: 训练LightGBM模型")
        print("="*60)
        
        lgb_model = lgb.LGBMClassifier(random_state=42, verbose=-1)
        
        param_dist = {
            'n_estimators': [100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.05, 0.1],
            'num_leaves': [15, 31],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0]
        }
        
        print("\n进行随机搜索调参...")
        random_search = RandomizedSearchCV(
            estimator=lgb_model,
            param_distributions=param_dist,
            n_iter=20,
            cv=3,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1,
            random_state=42
        )
        
        random_search.fit(self.X_train, self.y_train)
        
        print(f"\n最佳参数: {random_search.best_params_}")
        print(f"最佳交叉验证AUC: {random_search.best_score_:.4f}")
        
        self.models['lightgbm'] = random_search.best_estimator_
        
        return self
    
    def evaluate_models(self):
        print("\n" + "="*60)
        print("步骤8: 模型评估")
        print("="*60)
        
        for model_name, model in self.models.items():
            print(f"\n{'='*40}")
            print(f"评估模型: {model_name}")
            print(f"{'='*40}")
            
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1]
            
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            roc_auc = roc_auc_score(self.y_test, y_pred_proba)
            
            self.results[model_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'roc_auc': roc_auc,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
            print(f"\n准确率: {accuracy:.4f}")
            print(f"精确率: {precision:.4f}")
            print(f"召回率: {recall:.4f}")
            print(f"F1分数: {f1:.4f}")
            print(f"AUC: {roc_auc:.4f}")
            
            print(f"\n混淆矩阵:")
            cm = confusion_matrix(self.y_test, y_pred)
            print(cm)
            
            print(f"\n分类报告:")
            print(classification_report(self.y_test, y_pred))
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=['未流失', '流失'],
                       yticklabels=['未流失', '流失'])
            plt.title(f'{model_name} 混淆矩阵')
            plt.xlabel('预测标签')
            plt.ylabel('真实标签')
            plt.savefig(f'{model_name}_confusion_matrix.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color='darkorange', lw=2,
                    label=f'ROC曲线 (AUC = {roc_auc:.4f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('假阳性率')
            plt.ylabel('真阳性率')
            plt.title(f'{model_name} ROC曲线')
            plt.legend(loc="lower right")
            plt.savefig(f'{model_name}_roc_curve.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        return self
    
    def feature_importance(self):
        print("\n" + "="*60)
        print("特征重要性分析")
        print("="*60)
        
        for model_name, model in self.models.items():
            print(f"\n{'='*40}")
            print(f"{model_name} 特征重要性")
            print(f"{'='*40}")
            
            if model_name == 'logistic_regression':
                importance = np.abs(model.coef_[0])
                feature_importance = pd.DataFrame({
                    'feature': self.X_train.columns,
                    'importance': importance
                }).sort_values(by='importance', ascending=False)
            else:
                importance = model.feature_importances_
                feature_importance = pd.DataFrame({
                    'feature': self.X_train.columns,
                    'importance': importance
                }).sort_values(by='importance', ascending=False)
            
            print(f"\n前20个重要特征:")
            print(feature_importance.head(20))
            
            plt.figure(figsize=(12, 8))
            top_features = feature_importance.head(20)
            sns.barplot(x='importance', y='feature', data=top_features, palette='viridis')
            plt.title(f'{model_name} 特征重要性 (Top 20)')
            plt.xlabel('重要性')
            plt.ylabel('特征')
            plt.tight_layout()
            plt.savefig(f'{model_name}_feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        return self
    
    def compare_models(self):
        print("\n" + "="*60)
        print("步骤9: 模型性能比较")
        print("="*60)
        
        comparison_df = pd.DataFrame({
            '模型': ['逻辑回归', '随机森林', 'LightGBM'],
            '准确率': [
                self.results['logistic_regression']['accuracy'],
                self.results['random_forest']['accuracy'],
                self.results['lightgbm']['accuracy']
            ],
            '精确率': [
                self.results['logistic_regression']['precision'],
                self.results['random_forest']['precision'],
                self.results['lightgbm']['precision']
            ],
            '召回率': [
                self.results['logistic_regression']['recall'],
                self.results['random_forest']['recall'],
                self.results['lightgbm']['recall']
            ],
            'F1分数': [
                self.results['logistic_regression']['f1'],
                self.results['random_forest']['f1'],
                self.results['lightgbm']['f1']
            ],
            'AUC': [
                self.results['logistic_regression']['roc_auc'],
                self.results['random_forest']['roc_auc'],
                self.results['lightgbm']['roc_auc']
            ]
        })
        
        comparison_df = comparison_df.set_index('模型')
        print("\n模型性能比较表:")
        print(comparison_df.round(4))
        
        plt.figure(figsize=(12, 8))
        metrics = ['准确率', '精确率', '召回率', 'F1分数', 'AUC']
        x = np.arange(len(metrics))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(14, 8))
        rects1 = ax.bar(x - width, comparison_df.loc['逻辑回归', metrics], width, label='逻辑回归')
        rects2 = ax.bar(x, comparison_df.loc['随机森林', metrics], width, label='随机森林')
        rects3 = ax.bar(x + width, comparison_df.loc['LightGBM', metrics], width, label='LightGBM')
        
        ax.set_ylabel('分数')
        ax.set_title('模型性能比较')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.legend()
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        plt.figure(figsize=(10, 8))
        for model_name, result in self.results.items():
            fpr, tpr, _ = roc_curve(self.y_test, result['y_pred_proba'])
            roc_auc = roc_auc_score(self.y_test, result['y_pred_proba'])
            plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.4f})')
        
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('假阳性率')
        plt.ylabel('真阳性率')
        plt.title('所有模型 ROC 曲线比较')
        plt.legend(loc="lower right")
        plt.savefig('all_models_roc_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return self
    
    def generate_report(self):
        print("\n" + "="*60)
        print("步骤10: 生成项目说明文档")
        print("="*60)
        
        report_content = """# 客户流失预测项目报告

## 项目概述
本项目旨在使用机器学习技术预测电信行业的客户流失情况。通过分析客户的行为数据、消费记录和服务信息，建立预测模型来识别可能流失的客户，从而帮助企业采取预防性措施。

## 数据集说明
- 数据集来源: IBM Telco Customer Churn Dataset
- 数据样本数: 7043条记录
- 特征数量: 21个特征
- 目标变量: Churn (客户是否流失)

## 项目流程

### 1. 数据探索与分析 (EDA)
- 数据加载与初步探索
- 缺失值处理
- 特征分布分析
- 相关性分析
- 数据可视化

### 2. 数据预处理
- 编码处理 (Label Encoding, One-Hot Encoding)
- 特征标准化
- 处理数据不平衡 (SMOTE)
- 划分训练集和测试集

### 3. 模型训练与调参
使用三种机器学习模型进行训练和比较:

#### 逻辑回归 (Logistic Regression)
- 原理: 线性分类算法，适用于二分类问题
- 调参方法: 网格搜索 (GridSearchCV)
- 优化目标: ROC-AUC

#### 随机森林 (Random Forest)
- 原理: 集成学习方法，由多个决策树组成
- 调参方法: 网格搜索 (GridSearchCV)
- 优化目标: ROC-AUC

#### LightGBM
- 原理: 梯度提升决策树算法，高效且性能优异
- 调参方法: 网格搜索 (GridSearchCV)
- 优化目标: ROC-AUC

### 4. 模型评估
- 准确率 (Accuracy)
- 精确率 (Precision)
- 召回率 (Recall)
- F1分数 (F1-Score)
- AUC-ROC
- 混淆矩阵
- ROC曲线

## 模型性能比较

## 特征重要性分析

## 结论与建议

## 文件说明
- customer_churn_prediction.py: 主程序文件
- requirements.txt: 依赖包列表
- telco_customer_churn.csv: 数据集文件
- *.png: 可视化结果图表
"""
        
        with open('项目报告.md', 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print("项目报告已生成: 项目报告.md")
        
        return self

def main():
    print("="*60)
    print("客户流失预测项目")
    print("="*60)
    
    churn_prediction = CustomerChurnPrediction()
    
    churn_prediction.load_data()
    churn_prediction.exploratory_data_analysis()
    churn_prediction.data_preprocessing()
    churn_prediction.split_data()
    churn_prediction.train_logistic_regression()
    churn_prediction.train_random_forest()
    churn_prediction.train_lightgbm()
    churn_prediction.evaluate_models()
    churn_prediction.feature_importance()
    churn_prediction.compare_models()
    churn_prediction.generate_report()
    
    print("\n" + "="*60)
    print("项目执行完成!")
    print("="*60)
    print("\n生成的文件:")
    print("- telco_customer_churn.csv (数据集)")
    print("- churn_distribution.png (流失分布图)")
    print("- correlation_heatmap.png (相关性热力图)")
    print("- 各模型的混淆矩阵、ROC曲线、特征重要性图")
    print("- model_comparison.png (模型性能比较图)")
    print("- all_models_roc_comparison.png (所有模型ROC曲线比较图)")
    print("- 项目报告.md (项目说明文档)")

if __name__ == "__main__":
    main()
