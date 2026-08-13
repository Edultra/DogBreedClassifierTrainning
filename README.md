# 🐕 Dog Breed Model Trainer

This project uses **transfer learning** with TensorFlow/Keras to train a dog breed classifier that works in the browser via TensorFlow.js.

It already includes a pre-trained model. To run it on the web, simply open the index.html file running on a localhost Python server or WAMP (for the webcam to work correctly)

## 📋 Prerequisites

- Python 3.8+ installed
- pip (Python package manager)
- ~2GB of disk space
- Processor with computation capability (GPU recommended)

## 🚀 How to use

### 1️⃣ Install dependencies

Run the setup script to install all necessary dependencies:

```bash
py setup.py
```

On Windows, if you're using the project's virtual environment, prefer:

```bash
.venv\Scripts\python.exe setup.py
```

Or install manually:

```bash
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2️⃣ Train the model

Run the training script:

```bash
py train_model.py
```

On Windows with the project's virtual environment:

```bash
.venv\Scripts\python.exe train_model.py
```

**Estimated time:** 30-60 minutes (depending on your hardware)

The script will:
- ✅ Check images in subfolders
- ✅ Use transfer learning with MobileNetV2 (pre-trained on ImageNet)
- ✅ Train the model on your images
- ✅ Fine-tune for better accuracy
- ✅ Export to TensorFlow.js

### 3️⃣ Use the model in the browser

After training, the files will be updated:
- `model.json` - model topology
- `weights.bin` - trained model weights
- `metadata.json` - classes and settings

Open `index.html` in your browser (preferably on `localhost`):

```bash
# If you're using Python
py -m http.server 8000

# If you're using WAMP64
http://localhost:8000
```

Click the **"Start"** button to activate the webcam and start classification!

## 📁 Directory structure

```
tm-my-image-model/
├── index.html              # Web page with interface
├── train_model.py          # Main training script
├── setup.py                # Script to install dependencies
├── train/                  # Folder with training images
│   ├── Afghan/
│   ├── Boxer/
│   ├── Labrador/
│   └── ... (other breeds)
├── model.json              # Exported model
├── weights.bin             # Model weights
├── metadata.json           # Model metadata
└── README.md              # This file
```

## ⚙️ Training parameters

You can edit `train_model.py` to adjust:

```python
IMAGE_SIZE = (224, 224)      # Image size
BATCH_SIZE = 32              # Batch size
EPOCHS = 20                  # Number of epochs
VALIDATION_SPLIT = 0.2       # Validation proportion
LEARNING_RATE = 0.001        # Learning rate
```

## 🎯 How it works

1. **Transfer Learning**: Uses pre-trained MobileNetV2 (ImageNet) as base
2. **Data Augmentation**: Increases dataset with rotations, zoom, etc.
3. **Fine-tuning**: Adjusts the last layers for your specific classes
4. **Export**: Converts to TensorFlow.js to work in the browser

## 💡 Tips

- **More images = Better accuracy**: Try to have at least 20-50 images per class
- **Diverse images**: Use different angles, lighting, and backgrounds
- **GPU**: Use GPU to train much faster (10-20x faster)
- **Validation**: The model reserves 20% of images for automatic validation

## 🐛 Troubleshooting

### "ModuleNotFoundError: No module named 'tensorflow'"
→ Run: `py -m pip install tensorflow`

### Command `python` doesn't work on Windows
→ This is usually the Microsoft Store alias. Use `py` instead of `python`.

### Insufficient memory
→ Reduce `BATCH_SIZE` in `train_model.py`

### Model slow in browser
→ MobileNetV2 is optimized to be fast in browsers

### Webcam not working
→ Make sure you're on `localhost` or HTTPS

## 📊 Monitoring

During training, you'll see:
```
Epoch 1/20
100/100 [==============================] - 45s - loss: 2.1234 - accuracy: 0.7890 - val_loss: 1.8234 - val_accuracy: 0.8234
```

Look for:
- ✅ `accuracy` increasing (each epoch)
- ✅ `val_accuracy` close to `accuracy` (no overfitting)

## 📚 References

- [TensorFlow Documentation](https://www.tensorflow.org/)
- [TensorFlow.js](https://js.tensorflow.org/)
- [MobileNetV2 Paper](https://arxiv.org/abs/1801.04381)

## 📝 License

Free to use and modify!

---

**Questions?** Check the comments in `train_model.py` 🚀
