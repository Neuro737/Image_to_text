import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
import re
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# Проверка версий
print("Версия PyTorch:", torch.__version__)

DATA_FOLDER = Path(r'./')
IMAGE_FOLDER = DATA_FOLDER / "images"

# Загрузка данных
train_df = pd.read_csv(DATA_FOLDER / "train.csv")
test_df = pd.read_csv(DATA_FOLDER / "test.csv")

# Базовая функция для текста
def combine_texts(row):
    return f"{row['title']} {row['description']}"

# Подготовка данных
train_df["text"] = train_df.apply(combine_texts, axis=1)
test_df["text"] = test_df.apply(combine_texts, axis=1)

train_df["image_path"] = train_df["id"].apply(lambda x: str(IMAGE_FOLDER / f"{x}.jpg"))
test_df["image_path"] = test_df["id"].apply(lambda x: str(IMAGE_FOLDER / f"{x}.jpg"))

# Настройка устройства
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# Загрузка модели
MODEL_NAME = "jinaai/jina-clip-v2"
model = SentenceTransformer(MODEL_NAME, trust_remote_code=True)
model.to(DEVICE)

# Простой датасет
class SimpleProductDataset(Dataset):
    def __init__(self, df, is_train=True):
        self.df = df.reset_index(drop=True)
        self.is_train = is_train
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Текст
        text = row["text"]
        
        # Изображение
        try:
            image = Image.open(row["image_path"]).convert("RGB")
            image = image.resize((224, 224))
        except:
            image = Image.new('RGB', (224, 224), color='black')
        
        if self.is_train:
            label = float(row["label"])
            return text, image, label
        else:
            return row["id"], text, image

# Collate функции
def train_collate_fn(batch):
    texts, images, labels = zip(*batch)
    return list(texts), list(images), torch.tensor(labels, dtype=torch.float)

def test_collate_fn(batch):
    ids, texts, images = zip(*batch)
    return list(ids), list(texts), list(images)

# Простая модель
class SimpleClassifier(nn.Module):
    def __init__(self, input_dim=1024*2, hidden_dim=512, dropout=0.3):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
    def forward(self, x):
        return torch.sigmoid(self.network(x)).squeeze()

# Функция для создания сабмишена
def create_submission(model, classifier, test_loader, filename):
    classifier.eval()
    all_preds = []
    all_ids = []
    
    with torch.no_grad():
        for ids, texts, images in tqdm(test_loader, desc="Creating submission"):
            # Получаем эмбеддинги
            text_embeds = model.encode(texts, convert_to_tensor=True, device=DEVICE, batch_size=len(texts))
            image_embeds = model.encode(images, convert_to_tensor=True, device=DEVICE, batch_size=len(images))
            
            # Объединяем и предсказываем
            combined = torch.cat([text_embeds, image_embeds], dim=1)
            outputs = classifier(combined)
            
            all_preds.extend(outputs.cpu().numpy())
            all_ids.extend(ids)
    
    submission = pd.DataFrame({
        "id": all_ids,
        "y_pred": all_preds
    })
    
    submission.to_csv(filename, index=False)
    print(f"Submission saved: {filename}")

# Основное обучение
def main_training():
    # Разделение данных
    train_data, val_data = train_test_split(
        train_df, test_size=0.2, random_state=42, stratify=train_df['label']
    )
    
    # Датасеты
    train_dataset = SimpleProductDataset(train_data, True)
    val_dataset = SimpleProductDataset(val_data, True)
    test_dataset = SimpleProductDataset(test_df, False)
    
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=train_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, collate_fn=train_collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, collate_fn=test_collate_fn)
    
    # Модель и оптимизатор
    classifier = SimpleClassifier().to(DEVICE)
    optimizer = AdamW(classifier.parameters(), lr=1e-4, weight_decay=1e-5)
    loss_fn = nn.BCELoss()
    
    best_roc_auc = 0
    best_epoch = 0
    
    # Обучение
    for epoch in range(30):
        classifier.train()
        train_losses = []
        
        # Training
        for texts, images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/10 - Train"):
            # Получаем эмбеддинги
            with torch.no_grad():
                text_embeds = model.encode(texts, convert_to_tensor=True, device=DEVICE, batch_size=len(texts))
                image_embeds = model.encode(images, convert_to_tensor=True, device=DEVICE, batch_size=len(images))
            
            combined = torch.cat([text_embeds, image_embeds], dim=1)
            outputs = classifier(combined)
            loss = loss_fn(outputs, labels.to(DEVICE))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_losses.append(loss.item())
        
        # Validation
        classifier.eval()
        val_preds, val_labels = [], []
        
        with torch.no_grad():
            for texts, images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/10 - Val"):
                text_embeds = model.encode(texts, convert_to_tensor=True, device=DEVICE, batch_size=len(texts))
                image_embeds = model.encode(images, convert_to_tensor=True, device=DEVICE, batch_size=len(images))
                
                combined = torch.cat([text_embeds, image_embeds], dim=1)
                outputs = classifier(combined)
                
                val_preds.extend(outputs.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
        
        roc_auc = roc_auc_score(val_labels, val_preds)
        avg_loss = np.mean(train_losses)
        
        print(f"Epoch {epoch+1}: Loss = {avg_loss:.4f}, ROC-AUC = {roc_auc:.4f}")
        
        if roc_auc > best_roc_auc:
            best_roc_auc = roc_auc
            best_epoch = epoch + 1
            
            # Сохраняем лучшую модель и создаем сабмишн
            torch.save(classifier.state_dict(), f"best_model_epoch{epoch+1}.pth")
            create_submission(model, classifier, test_loader, f"submission_epoch{epoch+1}_auc{roc_auc:.4f}.csv")
    
    print(f"Best ROC-AUC: {best_roc_auc:.4f} at epoch {best_epoch}")
    return best_roc_auc

# Альтернативный подход: предварительное вычисление всех эмбеддингов
def precomputed_approach():
    print("Using precomputed embeddings approach...")
    
    # Предварительно вычисляем все эмбеддинги
    def compute_all_embeddings(df):
        texts = df["text"].tolist()
        image_paths = df["image_path"].tolist()
        
        # Текстовые эмбеддинги
        text_embeddings = model.encode(texts, show_progress_bar=True)
        
        # Визуальные эмбеддинги
        image_embeddings = []
        for img_path in tqdm(image_paths, desc="Computing image embeddings"):
            try:
                image = Image.open(img_path).convert("RGB")
                image = image.resize((224, 224))
                emb = model.encode(image, convert_to_tensor=False)
                image_embeddings.append(emb)
            except:
                image_embeddings.append(np.zeros(1024))  # fallback
        
        return np.array(text_embeddings), np.array(image_embeddings)
    
    # Вычисляем эмбеддинги
    train_text_embs, train_image_embs = compute_all_embeddings(train_df)
    test_text_embs, test_image_embs = compute_all_embeddings(test_df)
    
    # Объединяем эмбеддинги
    train_features = np.concatenate([train_text_embs, train_image_embs], axis=1)
    test_features = np.concatenate([test_text_embs, test_image_embs], axis=1)
    train_labels = train_df["label"].values
    
    # Простая модель на предвычисленных фичах
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    
    # Разделение на train/val
    X_train, X_val, y_train, y_val = train_test_split(
        train_features, train_labels, test_size=0.2, random_state=42, stratify=train_labels
    )
    
    # Обучаем классификатор
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    # Предсказания на validation
    val_preds = clf.predict_proba(X_val)[:, 1]
    roc_auc = roc_auc_score(y_val, val_preds)
    print(f"Precomputed approach ROC-AUC: {roc_auc:.4f}")
    
    # Предсказания на test
    test_preds = clf.predict_proba(test_features)[:, 1]
    
    # Создаем сабмишн
    submission = pd.DataFrame({
        "id": test_df["id"],
        "y_pred": test_preds
    })
    
    submission.to_csv(f"precomputed_submission_auc{roc_auc:.4f}.csv", index=False)
    print("Precomputed submission saved!")
    
    return roc_auc

# Запуск
if __name__ == "__main__":
    print("Starting training...")
    
    try:
        # Пробуем основной подход
        score = main_training()
        print(f"Main approach score: {score:.4f}")
    except Exception as e:
        print(f"Error in main approach: {e}")
        print("Falling back to precomputed approach...")
        score = precomputed_approach()
        print(f"Fallback approach score: {score:.4f}")
