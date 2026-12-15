#!/usr/bin/env python3

# Python packages
import cv2
import numpy as np

# ROS packages (python)
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import CompressedImage

from ultralytics import YOLO

# Messages
from sensor_msgs.msg import Image


class DetecteurBall:
    def __init__(self):
        self.bridge = CvBridge()
        #self.model = YOLO("votre fichier best.pt")
        self.subscriber = rospy.Subscriber('/raspicam_node/image/compressed', CompressedImage, self.camera_callback)
        #self.publisher = rospy.Publisher('/votre_topic', votre_Type, queue_size=10)

                    
    def camera_callback(self, img):
            rospy.loginfo('callback cam : image recu')
            self.localiserLaBallParYolo8(img, display=False)
            

    def localiserLaBallParYolo8(self, msg, display=False):
        self.found = False
        self.image = self.bridge.compressed_imgmsg_to_cv2(msg, desired_encoding='bgr8')
        ## votre code de detection
        cv2.imshow('image', self.image)
        cv2.waitKey(1)
        
        if display: 
            cv2.imshow('YOLO V8 Detection', self.res_plotted)
            cv2.waitKey(1)


if __name__ == '__main__':
    rospy.init_node('detecteur_ball_node')
    detecteur = DetecteurBall()
    rospy.spin()
