# Converted from firstcodingproject.ipynb
# Original notebook left unchanged.

# %% [cell 1: code]
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# %% [cell 2: code]
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import PolynomialFeatures

np.random.seed(42)
torch.manual_seed(42)

# %% [cell 3: code]
# Load the dataset from the CSV file
file_path1 = './gender_submission.csv'
file_path2 = './test.csv'
file_path3 = './train.csv'

# file_path1 = "/kaggle/input/datasets/tongluoshao/titanic/gender_submission.csv"
# file_path2 = "/kaggle/input/datasets/tongluoshao/titanic/test.csv"
# file_path3 = "/kaggle/input/datasets/tongluoshao/titanic/train.csv"

data_df1 = pd.read_csv(file_path1)
data_df2 = pd.read_csv(file_path2)
data_df3 = pd.read_csv(file_path3)

# %% [cell 4: code]
def preprocess_data(train_df, test_df):
    combined_df = pd.concat(
        [train_df.drop(columns=["Survived"]), test_df],
        ignore_index=True
    )

    combined_df["FamilySize"] = combined_df["SibSp"] + combined_df["Parch"] + 1
    combined_df["IsAlone"] = (combined_df["FamilySize"] == 1).astype(int)

    combined_df["Age"] = combined_df["Age"].fillna(combined_df["Age"].median())
    combined_df["Embarked"] = combined_df["Embarked"].fillna(combined_df["Embarked"].mode()[0])
    combined_df["Fare"] = combined_df["Fare"].fillna(combined_df["Fare"].median())

    numeric_cols = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize"]

    combined_df[numeric_cols] = (
        combined_df[numeric_cols] - combined_df[numeric_cols].mean()
    ) / combined_df[numeric_cols].std()

    combined_df = pd.get_dummies(
        combined_df,
        columns=["Sex", "Embarked"],
        drop_first=True
    )

    return combined_df.iloc[:len(train_df)], combined_df.iloc[len(train_df):]

# %% [cell 5: code]
def create_tensors(x, y):
    x_tensor = torch.tensor(x.values, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    return x_tensor, y_tensor

# %% [cell 6: code]
def training_loop(model, optimizer, loss_fn, train_loader, epochs=100):
    for epoch in range(epochs):
        model.train()

        total_loss = 0

        for x_batch, y_batch in train_loader:
            optimizer.zero_grad()

            outputs = model(x_batch)
            loss = loss_fn(outputs, y_batch)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if (epoch + 1) % 50 == 0:
            avg_loss = total_loss / len(train_loader)
            print(
                f"Epoch [{epoch + 1}/{epochs}], "
                f"Loss: {avg_loss:.4f}"
            )

# %% [cell 7: code]
def prediction_loop(model, X_test, threshold=0.5):
    model.eval()

    with torch.no_grad():
        test_outputs = model(X_test)
        test_probs = torch.sigmoid(test_outputs)

        predictions = (test_probs >= threshold).float().squeeze().numpy()

        submission_df = pd.DataFrame({
            'PassengerId': data_df2['PassengerId'],
            'Survived': predictions.astype(int)
        })

    return submission_df

# %% [cell 8: code]
def create_data_loaders(x_tensor, y_tensor):
    train_dataset = TensorDataset(x_tensor, y_tensor)
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True
    )
    return train_loader

# %% [cell 9: code]
from sklearn.model_selection import train_test_split

def split_data(x, y):
    x_train, x_val, y_train, y_val = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    return x_train, x_val, y_train, y_val

# %% [cell 10: code]
def add_logistic_relationship_features(train_x, test_x, y, top_n=8):
    """Use logistic regression coefficients to select useful pairwise features."""
    interaction_builder = PolynomialFeatures(
        degree=2,
        interaction_only=True,
        include_bias=False
    )

    train_candidates = interaction_builder.fit_transform(train_x)
    test_candidates = interaction_builder.transform(test_x)
    candidate_names = interaction_builder.get_feature_names_out(train_x.columns)

    logistic_model = LogisticRegression(
        penalty="l1",
        solver="liblinear",
        C=0.5,
        max_iter=1000,
        random_state=42
    )
    logistic_model.fit(train_candidates, y)

    coefficient_scores = pd.Series(
        np.abs(logistic_model.coef_[0]),
        index=candidate_names
    )

    interaction_scores = coefficient_scores[
        coefficient_scores.index.str.contains(" ")
    ].sort_values(ascending=False)

    selected_interactions = interaction_scores.head(top_n).index.tolist()

    train_with_relationships = train_x.copy()
    test_with_relationships = test_x.copy()

    train_candidates_df = pd.DataFrame(
        train_candidates,
        columns=candidate_names,
        index=train_x.index
    )
    test_candidates_df = pd.DataFrame(
        test_candidates,
        columns=candidate_names,
        index=test_x.index
    )

    for feature_name in selected_interactions:
        safe_name = "LR_" + feature_name.replace(" ", "_x_")
        train_with_relationships[safe_name] = train_candidates_df[feature_name]
        test_with_relationships[safe_name] = test_candidates_df[feature_name]

    print("Logistic regression relationship features:")
    for feature_name, score in interaction_scores.head(top_n).items():
        print(f"  {feature_name}: {score:.4f}")

    return train_with_relationships, test_with_relationships

# %% [cell 11: code]
from sklearn.model_selection import StratifiedKFold

def cross_validate_neural_network(x, y, threshold=0.35, epochs=100):
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    fold_losses = []
    fold_accuracies = []

    for fold, (train_idx, valid_idx) in enumerate(cv.split(x, y), start=1):
        x_train = x.iloc[train_idx]
        x_valid = x.iloc[valid_idx]

        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        x_train_tensor = torch.tensor(x_train.values, dtype=torch.float32)
        y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)

        x_valid_tensor = torch.tensor(x_valid.values, dtype=torch.float32)
        y_valid_tensor = torch.tensor(y_valid.values, dtype=torch.float32).unsqueeze(1)

        train_loader = create_data_loaders(x_train_tensor, y_train_tensor)

        model, optimizer, loss_fn = init_model(input_dim=x_train_tensor.shape[1])

        training_loop(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            train_loader=train_loader,
            epochs=epochs
        )

        model.eval()

        with torch.no_grad():
            valid_outputs = model(x_valid_tensor)
            valid_loss = loss_fn(valid_outputs, y_valid_tensor)

            valid_probs = torch.sigmoid(valid_outputs)
            valid_predictions = (valid_probs >= threshold).float()

            valid_accuracy = (valid_predictions == y_valid_tensor).float().mean()

        fold_losses.append(valid_loss.item())
        fold_accuracies.append(valid_accuracy.item())

        print(
            f"Fold {fold}: "
            f"Loss = {valid_loss.item():.4f}, "
            f"Accuracy = {valid_accuracy.item():.4f}"
        )

    print(f"Average Loss: {sum(fold_losses) / len(fold_losses):.4f}")
    print(f"Average Accuracy: {sum(fold_accuracies) / len(fold_accuracies):.4f}")

# %% [cell 12: code]
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
target = 'Survived'

train_df_processed, test_df_processed = preprocess_data(
    train_df=data_df3[features + [target]],
    test_df=data_df2[features]
)

train_df_processed = train_df_processed.astype(float)
test_df_processed = test_df_processed.astype(float)

y = data_df3[target]

x, test_df_processed = add_logistic_relationship_features(
    train_x=train_df_processed,
    test_x=test_df_processed,
    y=y,
    top_n=8
)

def init_model(input_dim):
    model = nn.Sequential(
        nn.Linear(input_dim, 16),
        nn.ReLU(),
        nn.Linear(16, 1)
    )
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss = nn.BCEWithLogitsLoss()

    return model, optimizer, loss

cross_validate_neural_network(
    x=x,
    y=y,
    threshold=0.50,
    epochs=100
)

x_train, x_valid, y_train, y_valid = split_data(x, y)

x_train_tensor = torch.tensor(x_train.values, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)

x_valid_tensor = torch.tensor(x_valid.values, dtype=torch.float32)
y_valid_tensor = torch.tensor(y_valid.values, dtype=torch.float32).unsqueeze(1)

train_loader = create_data_loaders(x_train_tensor, y_train_tensor)

print(f"Input dimension: {x_train_tensor.shape}")

model, optimizer, loss_fn = init_model(input_dim=x_train_tensor.shape[1])

training_loop(
    model=model,
    optimizer=optimizer,
    loss_fn=loss_fn,
    train_loader=train_loader,
    epochs=500
)

# Check validation performance
model.eval()

with torch.no_grad():
    val_outputs = model(x_valid_tensor)
    val_loss = loss_fn(val_outputs, y_valid_tensor)

    val_probs = torch.sigmoid(val_outputs)
    val_predictions = (val_probs >= 0.50).float()
    val_accuracy = (val_predictions == y_valid_tensor).float().mean()

print(f"Validation Loss: {val_loss.item():.4f}")
print(f"Validation Accuracy: {val_accuracy.item():.4f}")

# Retrain on all labeled data before predicting Kaggle test data
x_tensor, y_tensor = create_tensors(x, y)
train_loader = create_data_loaders(x_tensor, y_tensor)
model, optimizer, loss_fn = init_model(input_dim=x_tensor.shape[1])

training_loop(
    model=model,
    optimizer=optimizer,
    loss_fn=loss_fn,
    train_loader=train_loader,
    epochs=500
)

x_test = test_df_processed[x.columns]

submission_df = prediction_loop(
    model=model,
    X_test=torch.tensor(x_test.values, dtype=torch.float32),
    threshold=0.50
)

submission_df.to_csv("submission.csv", index=False)
