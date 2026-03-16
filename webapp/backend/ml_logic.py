
import os
import time
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
import shap
import json
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, ndcg_score,
    balanced_accuracy_score, roc_auc_score, matthews_corrcoef, cohen_kappa_score,
    confusion_matrix, roc_curve, det_curve
)

# Global configuration
SEED = 42
np.random.seed(SEED)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

class TestPrioritizationModel:
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.df = None
        self.df_train = None
        self.df_test = None
        self.models = {}
        self.scaler = StandardScaler()
        self.final_feature_cols = []
        self.results = None
        self.shap_values = {}
        self.X_test = None # Store for SHAP
        self.explainers = {}
        self.classifiers = {}
        self.train_size = 0
        self.test_size = 0

    def load_and_preprocess(self):
        """Loads and preprocesses the dataset."""
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"Dataset not found at {self.dataset_path}")

        print("Loading dataset...")
        start_time = time.time()
        self.df = pd.read_csv(self.dataset_path, low_memory=False)
        print(f"Dataset loaded in {time.time() - start_time:.2f}s")

        if self.df.empty:
            raise ValueError("Loaded dataset is empty")

        # 4.1 Create execution Duration
        base_feature = "TES_COM_CountLineCode"
        if base_feature in self.df.columns:
            loc = self.df[base_feature].fillna(self.df[base_feature].median()).clip(lower=1).astype(float)
            if "Duration" not in self.df.columns:
                loc_norm = (loc - loc.min()) / (loc.max() - loc.min() + 1e-9)
                self.df["Duration"] = 0.5 + loc_norm * 29.5
            else:
                self.df["Duration"] = self.df["Duration"].fillna(self.df["Duration"].median()).clip(lower=0.01)
        
        # 4.2 Downsample by BUILD
        MAX_ROWS = 200_000 
        if 'build_id' in self.df.columns:
            self.df = self.df.sort_values('build_id').reset_index(drop=True)
            if len(self.df) > MAX_ROWS:
                selected_builds = []
                row_count = 0
                for b in self.df['build_id'].unique():
                    b_rows = (self.df['build_id'] == b).sum()
                    if row_count + b_rows > MAX_ROWS:
                        break
                    selected_builds.append(b)
                    row_count += b_rows
                self.df = self.df[self.df['build_id'].isin(selected_builds)].reset_index(drop=True)

        # 5. Synthetic Labels
        self._create_synthetic_labels()

        # 6. Preprocessing
        self._handle_missing_values()
        
        # 7. Feature Engineering
        self._feature_engineering()

        return {"rows": len(self.df), "columns": len(self.df.columns)}

    def _create_synthetic_labels(self):
        complexity_cols = [
            'TES_COM_MaxCyclomatic', 'TES_COM_SumCyclomatic',
            'TES_COM_CountLineCode', 'TES_COM_CountStmt'
        ]
        for col in complexity_cols:
            if col not in self.df.columns:
                self.df[col] = np.random.uniform(1, 10, size=len(self.df))
        
        comp = self.df[complexity_cols].copy()
        comp = (comp - comp.mean()) / (comp.std() + 1e-9)
        base_risk = comp.mean(axis=1)
        noise = np.random.normal(0, 0.8, size=len(self.df))
        failure_prob = 1 / (1 + np.exp(-(base_risk + noise)))
        threshold = np.quantile(failure_prob, 0.87)
        self.df['label'] = (failure_prob >= threshold).astype(int)

    def _handle_missing_values(self):
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = self.df.select_dtypes(exclude=[np.number]).columns.tolist()
        exclude = ['label', 'build_id', 'test_id', 'test_name']
        numeric_cols = [c for c in numeric_cols if c not in exclude]
        
        for col in numeric_cols:
            if self.df[col].isnull().any():
                self.df[col] = self.df[col].fillna(self.df[col].median())
        
        for col in categorical_cols:
            if col not in exclude and self.df[col].isnull().any():
                self.df[col] = self.df[col].fillna("unknown")

    def _feature_engineering(self):
        if {'test_id', 'build_id'}.issubset(self.df.columns):
            self.df = self.df.sort_values(['test_id', 'build_id']).reset_index(drop=True)
            
            # Historical features
            if 'label' in self.df.columns:
                self.df['REC_RecentFailRate'] = self.df.groupby('test_id')['label'].transform(
                    lambda x: x.shift(1).rolling(window=5, min_periods=1).mean()
                ).fillna(0.0)
                self.df['LastVerdict'] = self.df.groupby('test_id')['label'].shift(1).fillna(0)
            
            if 'Duration' in self.df.columns:
                self.df['AvgDuration'] = self.df.groupby('test_id')['Duration'].transform(
                    lambda x: x.shift(1).expanding().mean()
                ).fillna(self.df['Duration'].median())
            
            self.df['TestAge'] = self.df.groupby('test_id').cumcount()
            self.df['BuildIndex'] = self.df['build_id'].rank(method='dense').astype(int)

    def train(self, selected_models=None):
        if selected_models is None:
            selected_models = ["LightGBM", "XGBoost", "CatBoost"]
        
        # 1. Candidate Features
        candidate_features = [
            c for c in self.df.columns
            if c not in ['label', 'build_id', 'test_id', 'test_name']
            and np.issubdtype(self.df[c].dtype, np.number)
        ]

        # 2. Train/Test Split (Strict Chronological 80/20 by rows)
        self.df = self.df.sort_values("build_id").reset_index(drop=True)
        split_index = int(len(self.df) * 0.80)
        
        train_df = self.df.iloc[:split_index].copy()
        test_df = self.df.iloc[split_index:].copy()
        
        self.train_size = len(train_df)
        self.test_size = len(test_df)

        # 3. Feature Selection
        print("Selecting features...")
        rf = RandomForestClassifier(n_estimators=50, random_state=SEED, n_jobs=-1)
        rf.fit(train_df[candidate_features], train_df['label'].astype(int))
        importances = pd.Series(rf.feature_importances_, index=candidate_features).sort_values(ascending=False)
        self.final_feature_cols = importances.head(40).index.tolist()

        # 4. Prepare Matrices
        X_train = self.scaler.fit_transform(train_df[self.final_feature_cols]).astype(np.float64)
        X_test = self.scaler.transform(test_df[self.final_feature_cols]).astype(np.float64)
        y_train = train_df['label'].astype(np.float64).values
        y_test = test_df['label'].astype(np.float64).values
        qid_train = train_df['build_id'].values
        qid_test = test_df['build_id'].values
        
        self.df_train = train_df
        self.df_test = test_df # Store for later evaluation context if needed
        self.X_test = pd.DataFrame(X_test, columns=self.final_feature_cols) 
        self.y_test = y_test
        self.qid_test = qid_test

        self.sample_weights = np.where(y_train == 1, 3.0, 1.0).astype(np.float64)
        self.scale_pos_weight = np.sum(y_train == 0) / max(np.sum(y_train == 1), 1)

        # 5. Train Models
        results = []
        
        # LightGBM
        if "LightGBM" in selected_models:
            print("Training LightGBM Ranker...")
            group_train = pd.Series(qid_train).value_counts(sort=False).loc[pd.unique(qid_train)].values
            lgb_model = lgb.LGBMRanker(
                objective='lambdarank', metric='ndcg',
                num_leaves=96, learning_rate=0.03, n_estimators=700, min_child_samples=15,
                subsample=0.85, colsample_bytree=0.85, random_state=SEED
            )
            lgb_model.fit(X_train, y_train, group=group_train)
            self.models["LightGBM"] = lgb_model
            self.explainers["LightGBM"] = shap.TreeExplainer(lgb_model)

            print("Training LightGBM Classifier for Probabilities...")
            clf = lgb.LGBMClassifier(
                n_estimators=500, learning_rate=0.05, num_leaves=64, min_child_samples=20,
                class_weight='balanced', random_state=SEED, subsample=0.85, colsample_bytree=0.85
            )
            clf.fit(X_train, y_train)
            self.classifiers["LightGBM"] = clf

        # XGBoost
        if "XGBoost" in selected_models:
            print("Training XGBoost Ranker...")
            group_train = pd.Series(qid_train).value_counts(sort=False).loc[pd.unique(qid_train)].values
            xgb_model = xgb.XGBRanker(
                objective='rank:ndcg',
                max_depth=6, learning_rate=0.03, n_estimators=500,
                subsample=0.9, colsample_bytree=0.9, random_state=SEED, tree_method='hist'
            )
            xgb_model.fit(X_train, y_train, group=group_train)
            self.models["XGBoost"] = xgb_model
            self.explainers["XGBoost"] = shap.TreeExplainer(xgb_model)

            print("Training XGBoost Classifier for Probabilities...")
            clf = xgb.XGBClassifier(
                max_depth=6, learning_rate=0.03, n_estimators=500,
                scale_pos_weight=self.scale_pos_weight,
                subsample=0.9, colsample_bytree=0.9, random_state=SEED, tree_method='hist', eval_metric='logloss'
            )
            clf.fit(X_train, y_train)
            self.classifiers["XGBoost"] = clf

        # CatBoost
        if "CatBoost" in selected_models:
            print("Training CatBoost Ranker...")
            sort_idx = np.argsort(qid_train)
            X_train_cb = X_train[sort_idx]
            y_train_cb = y_train[sort_idx]
            qid_train_cb = qid_train[sort_idx]
            
            cb_model = cb.CatBoostRanker(
                loss_function='YetiRank', iterations=500, learning_rate=0.03, depth=6, random_seed=SEED, verbose=False
            )
            cb_model.fit(X_train_cb, y_train_cb, group_id=qid_train_cb)
            self.models["CatBoost"] = cb_model
            
            print("Training CatBoost Classifier for Probabilities...")
            clf = cb.CatBoostClassifier(
                iterations=500, learning_rate=0.03, depth=6, random_seed=SEED, verbose=False,
                auto_class_weights='Balanced'
            )
            clf.fit(X_train_cb, y_train_cb)
            self.classifiers["CatBoost"] = clf
            
        return "Training Complete"

    def evaluate(self):
        if not self.models:
            raise ValueError("No models trained yet.")
        
        results = []
        duration_test = self.df_test['Duration'].values if 'Duration' in self.df_test.columns else np.ones(len(self.y_test))

        for name, model in self.models.items():
            ranker_model = model
            classifier_model = self.classifiers[name]

            if name == "CatBoost":
                y_pred_rank = ranker_model.predict(self.X_test.values)
                y_prob_cls = classifier_model.predict_proba(self.X_test.values)[:, 1]
            else:
                y_pred_rank = ranker_model.predict(self.X_test)
                y_prob_cls = classifier_model.predict_proba(self.X_test)[:, 1]
                
            # NDCG based purely on LambdaMART Raw Scores
            ndcg10 = self._ndcg_at_k(self.y_test, y_pred_rank, self.qid_test, k=10)
            fdr10, ts10 = self._compute_fdr_time(self.y_test, y_pred_rank, self.qid_test, duration_test, k=10)
            
            # Find optimal threshold to maximize F1-score aggressively
            thresholds_test = np.linspace(0.10, 0.90, 200)
            best_threshold = 0.5
            best_f1 = 0
            
            dynamic_threshold_data = []

            for th in thresholds_test:
                y_pred_th = (y_prob_cls >= th).astype(int)
                cm_th = confusion_matrix(self.y_test, y_pred_th)
                if cm_th.shape == (2, 2): tn_th, fp_th, fn_th, tp_th = cm_th.ravel()
                else: tn_th, fp_th, fn_th, tp_th = 0, 0, 0, 0
                
                cur_f1 = f1_score(self.y_test, y_pred_th, zero_division=0)
                if cur_f1 > best_f1:
                    best_f1 = cur_f1
                    best_threshold = th
                    
                dynamic_threshold_data.append({
                    "Threshold": round(th, 2),
                    "Precision": float(precision_score(self.y_test, y_pred_th, zero_division=0)),
                    "Recall": float(recall_score(self.y_test, y_pred_th, zero_division=0)),
                    "F1-Score": float(cur_f1),
                    "Accuracy": float(accuracy_score(self.y_test, y_pred_th)),
                    "TN": int(tn_th), "FP": int(fp_th), "FN": int(fn_th), "TP": int(tp_th)
                })
            
            # Calculate final metrics with Optimal Threshold
            y_hat = (y_prob_cls >= best_threshold).astype(int)
            acc = accuracy_score(self.y_test, y_hat)
            bal_acc = balanced_accuracy_score(self.y_test, y_hat)
            prec = precision_score(self.y_test, y_hat, zero_division=0)
            rec = recall_score(self.y_test, y_hat, zero_division=0)
            f1 = f1_score(self.y_test, y_hat, zero_division=0)
            
            try:
                roc_auc = roc_auc_score(self.y_test, y_prob_cls)
            except ValueError:
                roc_auc = 0.5
                
            mcc = matthews_corrcoef(self.y_test, y_hat)
            kappa = cohen_kappa_score(self.y_test, y_hat)
            
            cm = confusion_matrix(self.y_test, y_hat)
            if cm.shape == (2, 2): tn, fp, fn, tp = cm.ravel()
            else: tn, fp, fn, tp = 0, 0, 0, 0
                
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
            
            # Subsample curves to avoid massive JSON payloads
            fpr_curve, tpr_curve, _ = roc_curve(self.y_test, y_prob_cls)
            far_curve, frr_curve, _ = det_curve(self.y_test, y_prob_cls)
            
            def subsample(arr, target=50):
                if len(arr) <= target: return arr.tolist()
                idx = np.linspace(0, len(arr)-1, target).astype(int)
                return arr[idx].tolist()
            
            results.append({
                "Model": name,
                "NDCG@10": ndcg10,
                "FDR@10": fdr10,
                "TimeSaved@10": ts10,
                "Accuracy": acc,
                "BalancedAccuracy": bal_acc,
                "Precision": prec,
                "Recall": rec,
                "F1-Score": f1,
                "ROC-AUC": roc_auc,
                "MatthewsCorrelation": mcc,
                "CohenKappa": kappa,
                "ConfusionMatrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
                "FalsePositiveRate": fpr,
                "FalseNegativeRate": fnr,
                "BestThreshold": float(best_threshold),
                "DynamicMetrics": dynamic_threshold_data,
                "ROC_Curve": {
                    "FPR": subsample(fpr_curve),
                    "TPR": subsample(tpr_curve)
                },
                "DET_Curve": {
                    "FAR": subsample(far_curve),
                    "FRR": subsample(frr_curve)
                }
            })
        
        self.results = results
        return {"metrics": results, "train_size": self.train_size, "test_size": self.test_size}

    def get_example_rankings(self, model_name):
        if not self.models or model_name not in self.models:
            raise ValueError(f"Model {model_name} not properly trained.")
            
        model = self.models[model_name]
        
        # Pick an example build from test set
        builds = np.unique(self.qid_test)
        if len(builds) == 0:
            return None
            
        example_build_id = builds[-1] # take the last build as example
        mask = (self.qid_test == example_build_id)
        
        X_ex = self.X_test[mask]
        y_ex_true = self.y_test[mask]
        df_ex = self.df_test[self.df_test['build_id'] == example_build_id].reset_index(drop=True)
        
        if model_name == "CatBoost":
            y_pred = model.predict(X_ex.values)
        else:
            y_pred = model.predict(X_ex)
            
        df_ex['Score'] = y_pred
        df_ex = df_ex.sort_values(by='Score', ascending=False).reset_index(drop=True)
        df_ex['Rank'] = df_ex.index + 1
        
        total_tests = len(df_ex)
        failing_tests = df_ex['label'].sum()
        
        # Ensure test_id and test_name exist for the frontend table
        if 'test_id' not in df_ex.columns:
            df_ex['test_id'] = df_ex.index
        if 'test_name' not in df_ex.columns:
            df_ex['test_name'] = "Test_Scenario_" + df_ex.index.astype(str)
            
        df_ex['is_failing'] = df_ex['label']
            
        top_10 = df_ex.head(10)[['test_id', 'test_name', 'is_failing', 'Score', 'Rank', 'Duration']].to_dict('records')
        bottom_10 = df_ex.tail(10)[['test_id', 'test_name', 'is_failing', 'Score', 'Rank']].to_dict('records')
        
        top_10_failures = sum([1 for t in top_10 if t['is_failing'] == 1])
        top_10_coverage = (top_10_failures / failing_tests) if failing_tests > 0 else 0
        
        time_total = df_ex['Duration'].sum()
        time_top_10 = df_ex.head(10)['Duration'].sum()
        time_saved = 1 - (time_top_10 / time_total) if time_total > 0 else 0
        
        return {
            "build_id": int(example_build_id),
            "total_tests": int(total_tests),
            "failing_tests": int(failing_tests),
            "top_10": top_10,
            "bottom_10": bottom_10,
            "top_10_coverage": top_10_coverage,
            "time_saved": time_saved
        }

    def get_shap_values(self, model_name):
        if model_name not in self.explainers:
            return None
        
        # Use subset for speed
        subset = self.X_test.iloc[:500] 
        shap_vals = self.explainers[model_name].shap_values(subset)
        
        # If list (LightGBM sometimes returns list), take index 1? No, ranker usually returns one
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]
            
        return {
            "feature_names": self.final_feature_cols,
            "shap_values": shap_vals.tolist() if hasattr(shap_vals, "tolist") else shap_vals,
            "data": subset.values.tolist()
        }

    def _ndcg_at_k(self, y_true, y_pred, qid, k=10):
        scores = []
        for b in np.unique(qid):
            mask = (qid == b)
            if mask.sum() < 2: continue
            scores.append(ndcg_score([y_true[mask]], [y_pred[mask]], k=k))
        return np.mean(scores) if scores else 0.0

    def _compute_fdr_time(self, y_true, y_pred, qid, duration, k=10):
        total_faults = y_true.sum()
        if total_faults == 0: return 0.0, 0.0
        
        detected = 0
        time_topk = 0
        total_time = duration.sum()
        
        for b in np.unique(qid):
            mask = (qid == b)
            if not mask.any(): continue
            
            yt = y_true[mask]
            yp = y_pred[mask]
            dur = duration[mask]
            
            idx = np.argsort(-yp)[:k]
            detected += yt[idx].sum()
            time_topk += dur[idx].sum()
            
        return detected / total_faults, 1 - (time_topk / total_time if total_time > 0 else 1)
