import os
import io
import torch
from PIL import Image
from torchvision import models, transforms

from telegram import Update
from telegram.ext import ApplicationBuilder, MessageHandler, filters, ContextTypes


# =========================
# FIX for cloud environments
# =========================
os.environ["TORCH_HOME"] = "/tmp/torch"


# =========================
# AI MODEL (PyTorch)
# =========================
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.eval()

labels = models.ResNet18_Weights.DEFAULT.meta["categories"]

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])


def predict_image(image_bytes: bytes) -> str:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img)

    pred = torch.argmax(outputs[0])
    return labels[pred.item()]


# =========================
# TELEGRAM HANDLER
# =========================
async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    photo = update.message.photo[-1]
    file = await photo.get_file()
    image_bytes = await file.download_as_bytearray()

    result = predict_image(image_bytes)

    await update.message.reply_text(f"🤖 I think this is: {result}")


# =========================
# MAIN APP
# =========================
def main():
    TOKEN = os.getenv("TOKEN")

    if not TOKEN:
        raise ValueError("❌ TOKEN is not set in environment variables")

    app = ApplicationBuilder().token(TOKEN).build()

    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))

    print("🤖 Bot is running...")
    app.run_polling()


if __name__ == "__main__":
    main()