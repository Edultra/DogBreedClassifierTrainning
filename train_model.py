#!/usr/bin/env python3
"""
Script para treinar um modelo de classificação de raças de cães
e exportar para TensorFlow.js format
"""

import os
import sys
import json
import importlib.util
import numpy as np
import types
from pathlib import Path
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# Configurações
TRAIN_DIR = "train"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20
VALIDATION_SPLIT = 0.2
LEARNING_RATE = 0.001

def load_tfjs_keras_converter():
    """Carrega apenas o conversor Keras do TensorFlow.js no Windows."""
    spec = importlib.util.find_spec("tensorflowjs")
    if spec is None or spec.submodule_search_locations is None:
        raise ImportError("Pacote tensorflowjs não encontrado")

    package_dir = Path(next(iter(spec.submodule_search_locations)))

    if "tensorflowjs" not in sys.modules:
        tensorflowjs_package = types.ModuleType("tensorflowjs")
        tensorflowjs_package.__path__ = [str(package_dir)]
        sys.modules["tensorflowjs"] = tensorflowjs_package

    if "tensorflowjs.converters" not in sys.modules:
        converters_package = types.ModuleType("tensorflowjs.converters")
        converters_package.__path__ = [str(package_dir / "converters")]
        sys.modules["tensorflowjs.converters"] = converters_package

    from tensorflowjs.converters.keras_h5_conversion import save_keras_model
    return save_keras_model

def get_class_names():
    """Obtém a lista de classes (raças de cães) das pastas"""
    classes = sorted([d for d in os.listdir(TRAIN_DIR) 
                     if os.path.isdir(os.path.join(TRAIN_DIR, d))])
    return classes

def count_images():
    """Conta o número de imagens por classe"""
    classes = get_class_names()
    print("\n📊 Contando imagens...")
    print("=" * 50)
    
    total_images = 0
    for class_name in classes:
        class_dir = os.path.join(TRAIN_DIR, class_name)
        count = len([f for f in os.listdir(class_dir) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.gif'))])
        total_images += count
        print(f"{class_name:.<40} {count:>4} imagens")
    
    print("=" * 50)
    print(f"{'Total':.<40} {total_images:>4} imagens\n")
    return total_images

def create_model(num_classes):
    """Cria um modelo usando transfer learning com MobileNetV2"""
    print("🏗️  Criando modelo com transfer learning...")
    
    # Carregar MobileNetV2 pré-treinado
    base_model = MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Congelar pesos da base
    base_model.trainable = False
    
    # Criar novo modelo
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs, outputs)
    
    # Compilar
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"✅ Modelo criado com {num_classes} classes\n")
    return model, base_model

def train_model(model, base_model):
    """Treina o modelo"""
    print("🚀 Iniciando treinamento...\n")
    
    # Data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=VALIDATION_SPLIT
    )
    
    # Carregar dados de treinamento
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    
    validation_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Treinar
    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    
    print("\n✅ Treinamento concluído!\n")
    return history

def fine_tune_model(model, base_model):
    """Fine-tune do modelo - descongelar últimas camadas da base"""
    print("\n🔓 Iniciando fine-tuning...\n")
    
    # Descongelar as últimas 50 camadas da base
    base_model.trainable = True
    for layer in base_model.layers[:-50]:
        layer.trainable = False
    
    # Recompilar com learning rate menor
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE / 10),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Carregar dados novamente para fine-tune
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=VALIDATION_SPLIT
    )
    
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    
    validation_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
    
    # Fine-tune por menos epochs
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=2,
            restore_best_weights=True
        )
    ]
    
    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=5,
        callbacks=callbacks,
        verbose=1
    )
    
    print("\n✅ Fine-tuning concluído!\n")
    return history

def export_to_tfjs(model, classes):
    """Exporta o modelo para TensorFlow.js format"""
    print("\n📤 Exportando para TensorFlow.js...\n")

    # Converter para TensorFlow.js
    save_keras_model = load_tfjs_keras_converter()
    save_keras_model(model, ".")
    
    # Criar arquivo de metadata
    metadata = {
        "version": 2,
        "modelName": "DogBreedClassifier",
        "timeCreated": str(np.datetime64('today')),
        "userDefined": {
            "imageSize": IMAGE_SIZE[0]
        },
        "labels": classes
    }
    
    with open("metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✅ Modelo exportado com sucesso!")
    print(f"   - model.json")
    print(f"   - weights.bin")
    print(f"   - metadata.json\n")

def main():
    """Função principal"""
    print("\n" + "=" * 50)
    print("🐕 Treinador de Modelo de Raças de Cães")
    print("=" * 50 + "\n")
    
    # Verificar se a pasta train existe
    if not os.path.exists(TRAIN_DIR):
        print(f"❌ Erro: Pasta '{TRAIN_DIR}' não encontrada!")
        sys.exit(1)
    
    # Obter classes
    classes = get_class_names()
    if not classes:
        print(f"❌ Erro: Nenhuma classe encontrada em '{TRAIN_DIR}'!")
        sys.exit(1)
    
    print(f"📂 {len(classes)} classes encontradas\n")
    
    # Contar imagens
    total_images = count_images()
    if total_images == 0:
        print("❌ Erro: Nenhuma imagem encontrada!")
        sys.exit(1)
    
    # Criar modelo
    model, base_model = create_model(len(classes))
    model.summary()
    
    # Treinar
    train_model(model, base_model)
    
    # Fine-tune
    fine_tune_model(model, base_model)
    
    # Exportar
    export_to_tfjs(model, classes)
    
    print("=" * 50)
    print("🎉 Treinamento concluído com sucesso!")
    print("=" * 50 + "\n")
    
    print("Próximos passos:")
    print("1. Atualize seu navegador")
    print("2. Clique no botão 'Start'")
    print("3. O modelo agora usará as imagens que você forneceu!\n")

if __name__ == "__main__":
    main()
