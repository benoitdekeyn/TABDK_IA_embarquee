#!/usr/bin/env python3

import rospy
from geometry_msgs.msg import Twist


class ControleurMouvement:
    def __init__(self):
        self.rate = rospy.Rate(rospy.get_param('freq_control'))
        self.lin_x = 0.0
        self.ang_z = 0.0
        self.MODE_ARRET = 1
        self.mode = self.MODE_ARRET
        self.velocity = Twist()
        self.publisher = rospy.Publisher('cmd_vel', Twist, queue_size=1)
        
    def run(self):
        while not rospy.is_shutdown():
            try:
                if self.mode == self.MODE_ARRET:
                    self.drive(0.0,0.0)
                    
                self.publisher.publish(self.velocity)
                self.rate.sleep()

            except rospy.ROSInterruptException:
                #self.write_video()
                pass

    def drive(self, vit_lin, vit_ang):
        self.velocity.linear.x = vit_lin
        self.velocity.angular.z = vit_ang


if __name__ == '__main__':
    rospy.init_node('ctrl_mouv_node')
    cm = ControleurMouvement()
    cm.run()
    rospy.spin()