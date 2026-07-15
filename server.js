const express  = require('express');
const { spawn } = require('child_process');
const cors     = require('cors');
const path     = require('path');
const fs       = require('fs');
const os       = require('os');
const multer   = require('multer');

const app  = express();
const PORT = 3000;

app.use(cors());
app.use(express.json());
app.use(express.static(path.join(__dirname, 'public')));

const storage = multer.diskStorage({
  destination: (req, file, cb) => cb(null, os.tmpdir()),
  filename:    (req, file, cb) => cb(null, 'upload_' + Date.now() + '.csv')
});
const upload = multer({ storage });

// Detect python command
const pythonCmd = process.platform === 'win32' ? 'python' : 'python3';

// ── GET / ─────────────────────────────────────────────────────
app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

// ── POST /run-abc  (SSE streaming) ────────────────────────────
app.post('/run-abc', upload.single('csvfile'), (req, res) => {
  const {
    num_bees   = 10,
    iterations = 20,
    limit      = 5,
    target_col = 'default_payment_next_month'
  } = req.body;

  // Use uploaded file or local CSV fallback
  const localCSV = path.join(__dirname, 'cleaned_credit_card_data.csv');
  const csv_path = req.file
    ? req.file.path
    : (fs.existsSync(localCSV) ? localCSV : '');

  if (!csv_path) {
    res.status(400).json({ error: 'No CSV file found. Please upload your dataset.' });
    return;
  }

  const pythonCode = `
import sys, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

num_bees     = ${num_bees}
num_employed = num_bees // 2
num_onlooker = num_bees // 2
iterations   = ${iterations}
limit        = ${limit}
csv_path     = r"${csv_path.replace(/\\/g, '\\\\')}"
target_col   = "${target_col}"

def log(msg):
    print("LOG:" + str(msg), flush=True)

# ── Load Data ──────────────────────────────────────────────────
log("Loading dataset...")
df = pd.read_csv(csv_path)
if 'ID' in df.columns:
    df = df.drop(columns=['ID'])
if len(df) > 3000:
    df = df.sample(3000, random_state=42)
    log(f"Large dataset detected — sampled 3000 rows for speed")

y_raw = df[target_col].values
X_df  = df.drop(columns=[target_col])

num_cols = X_df.select_dtypes(include=[np.number]).columns
cat_cols = X_df.select_dtypes(exclude=[np.number]).columns

X_num = pd.DataFrame(
    SimpleImputer(strategy='median').fit_transform(X_df[num_cols]),
    columns=num_cols
).reset_index(drop=True)

if len(cat_cols) > 0:
    X_cat   = pd.get_dummies(X_df[cat_cols].reset_index(drop=True))
    X_final = pd.concat([X_num, X_cat], axis=1)
else:
    X_final = X_num

y = LabelEncoder().fit_transform(y_raw)
feature_names = X_final.columns.tolist()
num_features  = len(feature_names)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_final.values.astype(float))
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

log(f"Loaded: {X_final.shape[0]} rows, {num_features} features")

# ── Fitness Function ───────────────────────────────────────────
def fitness_function(solution):
    selected = [i for i,b in enumerate(solution) if b==1]
    if not selected:
        return 0.0
    model = LogisticRegression(max_iter=200, random_state=42)
    model.fit(X_train[:, selected], y_train)
    pred     = model.predict(X_test[:, selected])
    accuracy = accuracy_score(y_test, pred)
    feature_ratio = len(selected) / num_features
    return 0.9 * accuracy + 0.1 * (1 - feature_ratio)

# ── ABC Algorithm ──────────────────────────────────────────────
rng       = np.random.RandomState(42)
solutions = [rng.randint(0,2,num_features).tolist() for _ in range(num_employed)]
fitness   = [fitness_function(s) for s in solutions]
trial     = [0] * num_employed
best_fit  = max(fitness)
best_sol  = solutions[fitness.index(best_fit)].copy()
history   = []

for it in range(iterations):
    # Employed phase
    for i in range(num_employed):
        k = rng.choice([x for x in range(num_employed) if x!=i])
        ns = solutions[i].copy()
        for j in range(num_features):
            if solutions[i][j] != solutions[k][j] and rng.random()<0.5:
                ns[j] = 1 - ns[j]
        nf = fitness_function(ns)
        if nf > fitness[i]:
            solutions[i]=ns; fitness[i]=nf; trial[i]=0
        else:
            trial[i]+=1

    # Onlooker phase
    fa   = np.array(fitness)
    prob = fa - fa.min() + 1e-6; prob /= prob.sum()
    for _ in range(num_onlooker):
        i = rng.choice(num_employed, p=prob)
        k = rng.choice([x for x in range(num_employed) if x!=i])
        ns = solutions[i].copy()
        for j in range(num_features):
            if solutions[i][j]!=solutions[k][j] and rng.random()<0.5:
                ns[j]=1-ns[j]
        nf = fitness_function(ns)
        if nf > fitness[i]:
            solutions[i]=ns; fitness[i]=nf; trial[i]=0
        else:
            trial[i]+=1

    # Scout phase
    for i in range(num_employed):
        if trial[i] > limit:
            solutions[i]=rng.randint(0,2,num_features).tolist()
            fitness[i]=fitness_function(solutions[i]); trial[i]=0

    bi = int(np.argmax(fitness))
    if fitness[bi] > best_fit:
        best_fit=fitness[bi]; best_sol=solutions[bi].copy()

    n_sel = sum(best_sol)
    history.append({'iteration':it+1,'fitness':round(best_fit,4),'features':n_sel})
    log(f"Iteration {it+1}/{iterations} | Fitness: {best_fit:.4f} | Features: {n_sel}/{num_features}")

# ── Final model ────────────────────────────────────────────────
sel_idx   = [i for i,b in enumerate(best_sol) if b==1]
sel_names = [feature_names[i] for i in sel_idx]

final_model = LogisticRegression(max_iter=200, random_state=42)
final_model.fit(X_train[:, sel_idx], y_train)
y_pred    = final_model.predict(X_test[:, sel_idx])
final_acc = accuracy_score(y_test, y_pred)

# Save scaler params for prediction
scaler_mean = scaler.mean_.tolist()
scaler_std  = scaler.scale_.tolist()

result = {
    'selected_indices': sel_idx,
    'selected_names':   sel_names,
    'accuracy':         round(float(final_acc)*100, 2),
    'total_features':   num_features,
    'feature_names':    feature_names,
    'history':          history,
    'scaler_mean':      scaler_mean,
    'scaler_std':       scaler_std,
    'num_removed':      num_features - len(sel_idx)
}

print("RESULT:" + json.dumps(result), flush=True)
`;

  const pyFile = path.join(os.tmpdir(), 'abc_' + Date.now() + '.py');
  fs.writeFileSync(pyFile, pythonCode);

  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');

  const py = spawn(pythonCmd, [pyFile]);

  py.stdout.on('data', (data) => {
    for (const line of data.toString().split('\n')) {
      if (line.startsWith('LOG:')) {
        res.write(`data: ${JSON.stringify({ type: 'log', msg: line.slice(4) })}\n\n`);
      } else if (line.startsWith('RESULT:')) {
        try {
          const result = JSON.parse(line.slice(7));
          res.write(`data: ${JSON.stringify({ type: 'done', data: result })}\n\n`);
        } catch(e) {}
      }
    }
  });

  py.stderr.on('data', (d) => {
    const msg = d.toString();
    if (!msg.includes('Warning')) {
      res.write(`data: ${JSON.stringify({ type: 'log', msg: '⚠ ' + msg.trim() })}\n\n`);
    }
  });

  py.on('close', () => {
    try { fs.unlinkSync(pyFile); } catch(e) {}
    res.end();
  });
});

// ── POST /predict ──────────────────────────────────────────────
app.post('/predict', (req, res) => {
  const { values, selected_indices, feature_names, scaler_mean, scaler_std } = req.body;

  const pythonCode = `
import json, numpy as np
from sklearn.linear_model import LogisticRegression

values          = ${JSON.stringify(values)}
selected_indices = ${JSON.stringify(selected_indices)}
scaler_mean     = ${JSON.stringify(scaler_mean)}
scaler_std      = ${JSON.stringify(scaler_std)}

# We need training data to refit — use the saved CSV
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

csv_path   = r"${(req.body.csv_path || path.join(__dirname, 'cleaned_credit_card_data.csv')).replace(/\\/g, '\\\\')}"
target_col = "${req.body.target_col || 'default_payment_next_month'}"

df = pd.read_csv(csv_path)
if 'ID' in df.columns: df = df.drop(columns=['ID'])
y_raw = df[target_col].values
X_df  = df.drop(columns=[target_col])
num_cols = X_df.select_dtypes(include=[np.number]).columns
cat_cols = X_df.select_dtypes(exclude=[np.number]).columns
X_num = pd.DataFrame(SimpleImputer(strategy='median').fit_transform(X_df[num_cols]),columns=num_cols).reset_index(drop=True)
if len(cat_cols)>0:
    X_cat=pd.get_dummies(X_df[cat_cols].reset_index(drop=True))
    X_final=pd.concat([X_num,X_cat],axis=1)
else:
    X_final=X_num

y = LabelEncoder().fit_transform(y_raw)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_final.values.astype(float))
X_train,X_test,y_train,y_test = train_test_split(X_scaled,y,test_size=0.3,random_state=42)

# Refit model on selected features
model = LogisticRegression(max_iter=200,random_state=42)
model.fit(X_train[:,selected_indices], y_train)

# Build user input row
num_features = X_final.shape[1]
feature_names_list = X_final.columns.tolist()
full_row = np.zeros((1, num_features))
for idx in selected_indices:
    fname = feature_names_list[idx]
    raw_val = values.get(fname, values.get(str(idx), 0))
    try:
        full_row[0, idx] = float(raw_val) if raw_val != '' else 0.0
    except:
        full_row[0, idx] = 0.0

full_row_scaled  = scaler.transform(full_row)
user_selected    = full_row_scaled[:, selected_indices]
prediction       = int(model.predict(user_selected)[0])
proba            = model.predict_proba(user_selected)[0].tolist()

print(json.dumps({'prediction': prediction, 'probability': proba}))
`;

  const pyFile = path.join(os.tmpdir(), 'pred_' + Date.now() + '.py');
  fs.writeFileSync(pyFile, pythonCode);

  let output = '';
  const py   = spawn(pythonCmd, [pyFile]);
  py.stdout.on('data', d => { output += d.toString(); });
  py.on('close', () => {
    try { fs.unlinkSync(pyFile); } catch(e) {}
    try {
      const result = JSON.parse(output.trim());
      res.json(result);
    } catch(e) {
      res.status(500).json({ error: 'Prediction failed: ' + output });
    }
  });
});

app.listen(PORT, () => {
  console.log(`\n  🐝  BABC App running at http://localhost:${PORT}\n`);
});
