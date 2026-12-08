import sys
import time
import cv2
import serial
import torch
import torch.nn as nn
import torch.nn.functional as F
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtCore import QThread, pyqtSlot, QTimer, QDateTime
from PyQt5.QtCore import (Qt, pyqtSignal)
from PyQt5.QtGui import QImage, QPixmap
#from jetcam.csi_camera import CSICamera
#from keras.models import load_model
from PIL import Image
#from keras.preprocessing import image
import numpy as np
#from keras.applications.inception_v3 import preprocess_input
from gui_class import *
import torchvision.transforms as transforms
import PIL.Image
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# 路径解析：所有资源都相对仓库根目录，不再写死本机绝对路径
#   ROOT/models/best_model.pth   模型权重（从 GitHub Release 下载）
#   ROOT/assets/*.png|jpg        界面素材
#   ROOT/result.txt              交易流水（已 gitignore）
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = Path(os.environ.get("FRUIT_MODEL", ROOT / "models" / "best_model.pth"))
ASSETS_DIR = ROOT / "assets"
RESULT_FILE = ROOT / "result.txt"

mean = torch.Tensor([0.5, 0.5, 0.5])
std = torch.Tensor([0.5, 0.5, 0.5])
device = torch.device('cpu')

def to_device(data, device):
    """Move tensor(s) to chosen device"""
    if isinstance(data, (list,tuple)):
        return [to_device(x, device) for x in data]
    return data.to(device, non_blocking=True)

def preprocess(image):
    global device
    device = torch.device('cpu')
    #image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    #image = PIL.Image.fromarray(image)
    image = transforms.functional.to_tensor(image).to(device)
    #image.sub_(mean[:, None, None]).div_(std[:, None, None])
    return image[None, ...]

def predict_image(img, model):
    # Convert to a batch of 1
    xb = to_device(img.unsqueeze(0), device)
    # Get predictions from model
    yb = model(xb)
    #print(yb)
    # Pick index with highest probability
    preds  = F.softmax(yb)
    print(preds)
    # Retrieve the class label
    return preds[0]

classes = ['apple', 'banana', 'grapes', 'kiwi', 'mango', 'orange', 'pear', 'pineapple', 'pomegranate', 'watermelon']


class ImageClassificationBase(nn.Module):
    def training_step(self, batch):
        images, labels = batch 
        out = self(images)                  # Generate predictions
        loss = F.cross_entropy(out, labels) # Calculate loss
        return loss
    
    def validation_step(self, batch):
        images, labels = batch 
        out = self(images)                    # Generate predictions
        loss = F.cross_entropy(out, labels)   # Calculate loss
        acc = accuracy(out, labels)           # Calculate accuracy
        return {'val_loss': loss.detach(), 'val_acc': acc}
        
    def validation_epoch_end(self, outputs):
        batch_losses = [x['val_loss'] for x in outputs]
        epoch_loss = torch.stack(batch_losses).mean()   # Combine losses
        batch_accs = [x['val_acc'] for x in outputs]
        epoch_acc = torch.stack(batch_accs).mean()      # Combine accuracies
        return {'val_loss': epoch_loss.item(), 'val_acc': epoch_acc.item()}
    
    def epoch_end(self, epoch, result):
        print("Epoch [{}], train_loss: {:.4f}, val_loss: {:.4f}, val_acc: {:.4f}".format(epoch, result['train_loss'], result['val_loss'], result['val_acc']))


class Fruit360CnnModel(ImageClassificationBase):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            
            nn.Conv2d(3, 16, kernel_size=2, padding=1), 
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 16 X 256 X 256
 
 
            nn.Conv2d(16, 32, kernel_size=2, stride=1, padding=1), 
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 32 X 128 X 128
 
 
            nn.Conv2d(32, 64, kernel_size=2, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(4, 4), # 64 X 32 X 32
 
 
            nn.Flatten(), 
            nn.Dropout(0.3),
            nn.ReLU(),
            nn.Linear(64*32*32, 10))
        
    def forward(self, xb):
      return self.network(xb)

def predict(model, img, target_size):
    if img.size != target_size:
        img = img.resize(target_size)
    x = image.img_to_array(img)  # 将图片转化成数组
    x = np.expand_dims(x, axis=0)  # 拓展维度
    x = preprocess_input(x)  # 预处理
    preds = model.predict(x)
    return preds[0]


class Thread(QThread):
    changePixmap = pyqtSignal(QImage)
    changePixmap2 = pyqtSignal(int)
    changePixmap3 = pyqtSignal(int)
    model = torch.load(MODEL_PATH, map_location=device)
    print(model)
    # model = load_model('fruits_model.h5')
    def run(self):
        global weight, weight_now
        #camera0 = CSICamera(capture_device=0, width=512, height=512)
        cap = cv2.VideoCapture(0)
        while True:
            #frame= camera0.read()
            ret, frame = cap.read()
            if ret:
                rgbImage = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgbImage.shape

                bytesPerLine = ch * w
                convertToQtFormat = QImage(rgbImage.data, w, h, bytesPerLine, QImage.Format_RGB888)
                p = convertToQtFormat.scaled(640, 480, Qt.KeepAspectRatio)
                self.changePixmap.emit(p)
                if max(weight) - min(weight) <= 2 and weight[-1] > 10 and abs(weight[-1] - weight_now) > 2:
                    weight_now = weight[-1]
                    img = Image.fromarray(rgbImage)  
                    img = img.resize((192,192))
                    data = preprocess(img)
                    data = data.reshape([ data.shape[1], data.shape[2], data.shape[3]])
                    preds = predict_image(data,self.model)
                    print(preds)
                    preds = list(preds)
                    if max(preds) >= 0.5:
                        pred_index = preds.index(max(preds))
                        self.changePixmap3.emit(pred_index)
                        self.changePixmap2.emit(1)
                    else:
                        pred_index = -1
                        self.changePixmap3.emit(pred_index)
                        self.changePixmap2.emit(2)


                else:
                    if (weight[-1] == 0):
                        weight_now = 0
                        self.changePixmap2.emit(0)
                    # 预测部分


class Thread2(QThread):
    changePixmap = pyqtSignal(int)

    def run(self):
        global layoutcontinue
        while True:
            try:
                ser = serial.Serial("/dev/ttyTHS1", 9600, timeout=1)
                time.sleep(0.5)
                print("serial is ok")

                while True:
                    line = ser.readline()
                    weight_ = line[:-3]
                    while True in list((i in weight_) for i in b' g\r\n') or weight_ == b'':
                        line = ser.readline()
                        weight_ = line[:-3]
                    weight_now = int(weight_)
                    print(weight_now)
                    self.changePixmap.emit(weight_now)



            except:
                time.sleep(0.5)
                print("serial has an error,try again")


class GUI(QtWidgets.QWidget):
    def __init__(self):
        QtWidgets.QWidget.__init__(self)
        self.ui = Ui_Form()
        self.ui.setupUi(self)
        self.weight = 0
        self.total_price = 0.0
        self.fruit_price = 0.0
        self.fruit_variety = None
        self.time = None
        th = Thread(self)
        th.changePixmap.connect(self.setImage)
        th.changePixmap2.connect(self.set_state)
        th.changePixmap3.connect(self.resultshow)
        th.start()
        th2 = Thread2(self)
        th2.changePixmap.connect(self.setWeight)
        th2.start()
        self.showFullScreen()
        timer = QTimer(self)
        timer.timeout.connect(self.showtime)
        timer.start()

    @pyqtSlot(QImage)
    def setImage(self, image):
        self.ui.label.setPixmap(QPixmap.fromImage(image))

    @pyqtSlot(int)
    def setWeight(self, weight_):
        global weight
        _translate = QtCore.QCoreApplication.translate
        self.ui.label_3.setText(_translate("Form",
                                           "<html><head/><body><p align=\"center\"><span style=\" font-size:72pt; font-weight:600;\">重量：</span><span style=\" font-size:72pt;\">%d g</span></p></body></html>" % weight_))

        weight.pop(0)
        weight.append(weight_)
        #print(weight[-1])

    @pyqtSlot(int)
    def set_state(self, state):
        global weight
        _translate = QtCore.QCoreApplication.translate
        if state == 1:
            self.ui.label_2.setText(_translate("Form",
                                               "<html><head/><body><p align=\"center\"><span style=\" font-size:48pt; font-weight:600; color:#ffffff;\">当前状态：</span></p><p align=\"center\"><span style=\" font-size:48pt;\">检测完成</span></p><p align=\"center\"><span style=\" font-size:48pt;\">请支付%.1f元</span></p></body></html>" % self.total_price))
            self.ui.label_6.setPixmap(QPixmap(str(ASSETS_DIR / "zhifu2.png")).scaled(400, 400, Qt.KeepAspectRatio))
            with open(RESULT_FILE, "a+", encoding="utf-8") as f:
                f.write(
                    self.time + " " + self.fruit_variety + " %.2f" % self.fruit_price + "  %d g" % self.weight + " %.1f" % self.total_price + "\n")

        elif state == 0:
            self.ui.label_2.setText(_translate("Form",
                                               "<html><head/><body><p align=\"center\"><span style=\" font-size:48pt; font-weight:600; color:#ffffff;\">当前状态：</span></p><p align=\"center\"><span style=\" font-size:48pt;\">等待检测</span></p><p align=\"center\"><span style=\" font-size:48pt;\">请放入果蔬</span></p></body></html>"))
            self.ui.label_4.setText(_translate("Form",
                                               "<html><head/><body><p align=\"center\"><span style=\" font-size:48pt; font-weight:600;\">品种：</span><span style=\" font-size:48pt;\">%s</span></p><p align=\"center\"><span style=\" font-size:48pt; font-weight:600;\">单价:</span><span style=\" font-size:48pt;\">%.2f元/千克</span></p><p align=\"center\"><span style=\" font-size:48pt; font-weight:600;\">总价：</span><span style=\" font-size:48pt;\">%.1f元</span></p></body></html>"
                                               % ("无", 0.0, 0.0)
                                               ))
            self.ui.label_6.setPixmap(QPixmap(str(ASSETS_DIR / "welcome.jpg")).scaled(400, 400, Qt.KeepAspectRatio))
        else:
            self.ui.label_2.setText(_translate("Form",
                                               "<html><head/><body><p align=\"center\"><span style=\" font-size:48pt; font-weight:600; color:#ffffff;\">当前状态：</span></p><p align=\"center\"><span style=\" font-size:48pt;\">检测失败</span></p><p align=\"center\"><span style=\" font-size:48pt;\">当前放置物品不是果蔬</span></p><p align=\"center\"><span style=\" font-size:48pt;\">请重新放置！</span></p></body></html>"))
            self.ui.label_6.setPixmap(QPixmap(str(ASSETS_DIR / "welcome.jpg")).scaled(400, 400, Qt.KeepAspectRatio))

    def showtime(self):
        _translate = QtCore.QCoreApplication.translate
        datatime = QDateTime.currentDateTime()
        text = datatime.toString()
        datalist = text.split(" ")
        #print(datalist)
        text = datalist[-1] + "年" + datalist[1] + datalist[2] + "日 " + datalist[-2]
        self.time = text
        self.ui.label_5.setText(_translate("Form",
                                           "<html><head/><body><p align=\"center\"><span style=\" font-size:20pt; font-weight:600;\">%s</span></p></body></html>" % text))

    @pyqtSlot(int)
    def resultshow(self, prd_index):
        _translate = QtCore.QCoreApplication.translate
        global variety, price, weight_now
        fruit_variety = variety[prd_index]
        print(fruit_variety)
        fruit_price = price[fruit_variety]
        print(fruit_price)
        total_price = fruit_price * weight_now / 1000
        self.total_price = total_price
        self.fruit_price = fruit_price
        self.fruit_variety = fruit_variety
        self.weight = weight_now
        self.ui.label_4.setText(_translate("Form",
                                           "<html><head/><body><p align=\"center\"><span style=\" font-size:48pt; font-weight:600;\">品种：</span><span style=\" font-size:48pt;\">%s</span></p><p align=\"center\"><span style=\" font-size:48pt; font-weight:600;\">单价:</span><span style=\" font-size:48pt;\">%.2f元/千克</span></p><p align=\"center\"><span style=\" font-size:48pt; font-weight:600;\">总价：</span><span style=\" font-size:48pt;\">%.1f元</span></p></body></html>"
                                           % (fruit_variety, fruit_price, total_price)
                                           ))


if __name__ == '__main__':
    weight = [0 for i in range(6)]
    weight_now = 0
    # variety = ["apple", "banana", "corn", "orange", "pineapple", "watermelon", "error"]
    variety = ['apple', 'banana', 'grapes', 'kiwi', 'mango', 'orange', 'pear', 'pineapple', 'pomegranate', 'watermelon', 'error']
    price = {"apple": 8, "banana": 4.5, "grapes": 2.7, "kiwi": 10, "mango": 8.2, "orange": 5.6, "error": 0,"pear": 7, "pineapple": 7.5, "pomegranate": 4.5, "watermelon": 5}
    app = QtWidgets.QApplication(sys.argv)
    window = GUI()
    window.show()
    sys.exit(app.exec_())
