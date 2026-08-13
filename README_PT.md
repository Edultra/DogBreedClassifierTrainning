# 🐕 Treinador de Modelo de Raças de Cães

Este projeto usa **transfer learning** com TensorFlow/Keras para treinar um classificador de raças de cães que funciona no navegador via TensorFlow.js.

## 📋 Pré-requisitos

- Python 3.8+ instalado
- pip (gerenciador de pacotes Python)
- ~2GB de espaço em disco
- Processador com capacidade de computation (GPU recomendado)

## 🚀 Como usar

### 1️⃣ Instalar dependências

Execute o script de setup para instalar todas as dependências necessárias:

```bash
py setup.py
```

No Windows, se estiver usando o ambiente virtual do projeto, prefira:

```bash
.venv\Scripts\python.exe setup.py
```

Ou instale manualmente:

```bash
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2️⃣ Treinar o modelo

Execute o script de treinamento:

```bash
py train_model.py
```

No Windows com o ambiente virtual do projeto:

```bash
.venv\Scripts\python.exe train_model.py
```

**Tempo estimado:** 30-60 minutos (dependendo do seu hardware)

O script irá:
- ✅ Verificar as imagens nas subpastas
- ✅ Usar transfer learning com MobileNetV2 (pré-treinado no ImageNet)
- ✅ Treinar o modelo nas suas imagens
- ✅ Fazer fine-tuning para melhor acurácia
- ✅ Exportar para TensorFlow.js

### 3️⃣ Usar o modelo no navegador

Após o treinamento, os arquivos serão atualizados:
- `model.json` - topologia do modelo
- `weights.bin` - pesos do modelo treinado
- `metadata.json` - classes e configurações

Abra `index.html` no navegador (preferencialmente em `localhost`):

```bash
# Se estiver usando Python
py -m http.server 8000

# Se estiver usando WAMP64
http://localhost:8000
```

Clique no botão **"Start"** para ativar a webcam e começar a classificação!

## 📁 Estrutura de diretórios

```
tm-my-image-model/
├── index.html              # Página web com interface
├── train_model.py          # Script principal de treinamento
├── setup.py                # Script para instalar dependências
├── train/                  # Pasta com imagens de treinamento
│   ├── Afghan/
│   ├── Boxer/
│   ├── Labrador/
│   └── ... (outras raças)
├── model.json              # Modelo exportado
├── weights.bin             # Pesos do modelo
├── metadata.json           # Metadata do modelo
└── README.md              # Este arquivo
```

## ⚙️ Parâmetros do treinamento

Você pode editar `train_model.py` para ajustar:

```python
IMAGE_SIZE = (224, 224)      # Tamanho das imagens
BATCH_SIZE = 32              # Tamanho do lote
EPOCHS = 20                  # Número de épocas
VALIDATION_SPLIT = 0.2       # Proporção de validação
LEARNING_RATE = 0.001        # Taxa de aprendizado
```

## 🎯 Como funciona

1. **Transfer Learning**: Usa MobileNetV2 pré-treinado (ImageNet) como base
2. **Data Augmentation**: Aumenta o dataset com rotações, zoom, etc.
3. **Fine-tuning**: Ajusta as últimas camadas para suas classes específicas
4. **Export**: Converte para TensorFlow.js para funcionar no navegador

## 💡 Dicas

- **Mais imagens = Melhor acurácia**: Procure ter pelo menos 20-50 imagens por classe
- **Imagens diversas**: Use ângulos, iluminação e fundos diferentes
- **GPU**: Use GPU para treinar muito mais rápido (10-20x mais rápido)
- **Validação**: O modelo reserva 20% das imagens para validação automática

## 🐛 Resolução de problemas

### "ModuleNotFoundError: No module named 'tensorflow'"
→ Execute: `py -m pip install tensorflow`

### Comando `python` não funciona no Windows
→ Isso normalmente é o alias da Microsoft Store. Use `py` no lugar de `python`.

### Memória insuficiente
→ Reduza `BATCH_SIZE` em `train_model.py`

### Modelo lento no navegador
→ MobileNetV2 é otimizado para ser rápido em navegadores

### Webcam não funciona
→ Certifique-se de estar em `localhost` ou HTTPS

## 📊 Monitoramento

Durante o treinamento, você verá:
```
Epoch 1/20
100/100 [==============================] - 45s - loss: 2.1234 - accuracy: 0.7890 - val_loss: 1.8234 - val_accuracy: 0.8234
```

Procure por:
- ✅ `accuracy` aumentando (cada época)
- ✅ `val_accuracy` próximo a `accuracy` (sem overfitting)

## 📚 Referências

- [TensorFlow Documentation](https://www.tensorflow.org/)
- [TensorFlow.js](https://js.tensorflow.org/)
- [MobileNetV2 Paper](https://arxiv.org/abs/1801.04381)

## 📝 Licença

Livre para usar e modificar!

---

**Dúvidas?** Consulte os comentários no `train_model.py` 🚀
