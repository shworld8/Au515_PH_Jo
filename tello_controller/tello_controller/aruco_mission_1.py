import rclpy
from rclpy.node import Node
import numpy as np

from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image

from tello_msgs.srv import TelloAction
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge, CvBridgeError  # Package to convert between ROS and OpenCV Images

import cv2
import cv2.aruco as aruco

from .Pid import PID


class ActionManager(Node):
    def __init__(self):
        Node.__init__(self, 'controller_manager')
        self.cli = self.create_client(TelloAction, '/drone1/tello_action')
        while not self.cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('service not available, waiting again...')
        self.req = TelloAction.Request()

    def ask_for_takeoff(self):
        self.req.cmd = "takeoff"
        self.future = self.cli.call_async(self.req)

    def ask_for_landing(self):
        self.req.cmd = "land"
        self.future = self.cli.call_async(self.req)


class Controller(Node):
    def __init__(self):
        Node.__init__(self, 'controller')

        self.aruco_detector = aruco.ArucoDetector(aruco.getPredefinedDictionary(aruco.DICT_6X6_250), aruco.DetectorParameters())    #aruco config

        # Controls Forward/Backward (Distance)
        self.pid_dist = PID(Kp=0.8, Kd=0.4, Ki=0)  

        # Controls Left/Right (Lateral)
        self.pid_lat = PID(Kp=0.8, Kd=0.4, Ki=0)

        # Controls Up/Down (Vertical)
        self.pid_vert = PID(Kp=0.9, Kd=0.3, Ki=0)

        # Controls Rotation (Yaw)
        self.pid_yaw = PID(Kp=0.4, Kd=0.2, Ki=0) 

        self.cmd_vel_publisher_ = self.create_publisher(Twist, '/drone1/cmd_vel', 10)   #publisher for velocity commands
        self.create_timer(0.5, self.cmd_vel_loop)   #cmd_vel_loop called each 0.5s

        # Init desired velocities
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.v_yaw = 0.0

        self.image_subscription_ = self.create_subscription(Image, '/drone1/image_raw', self.image_callback, qos_profile=qos_profile_sensor_data)   #subscriber for image
        self.display_image = True
        
        self.br = CvBridge()    # Used to convert between ROS and OpenCV images


    def cmd_vel_loop(self):
        """
        I'm used to publish every 0.5 seconds the velocity command.
        You don't need to modify it, just modify vx, vy and v_yaw when you need it.
        """
        msg = Twist()
        msg.linear.x = self.vx
        msg.linear.y = self.vy
        msg.linear.z = self.vz
        msg.angular.z = self.v_yaw
        self.cmd_vel_publisher_.publish(msg)


    def image_callback(self, data):
        """ Method called whenever a new image is published on /drone1/image topic """
        try:
            cv_image = self.br.imgmsg_to_cv2(data)
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)

            corners, ids, _ = self.aruco_detector.detectMarkers(gray)

            gray = aruco.drawDetectedMarkers(gray, corners)

            if len(corners) > 0:
                print("TAG SEEN %s"%ids)
                #TODO : Here, write your controller
                #From the corners information, set the right command speed
                #Like self.vx, self.vy, self.v_yaw, to control the UAV
                
                MTX = np.array([[921.9938565545156, 0.0, 480.5],
                                [0.0, 921.9938565545156, 360.5],
                                [0.0, 0.0, 1.0]], dtype=np.float64)

                DIST = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

                marker_length = 0.2
                half_length = marker_length / 2.0

                # For each detected marker: solvePnP and draw coordinate axes
                for i, c in enumerate(corners):
                    img_pts = c.reshape(-1, 2).astype(np.float32)

                    # Define the 3D object points for the marker corners 
                    obj_pts = np.array([
                        [-half_length,  half_length, 0.0],
                        [ half_length,  half_length, 0.0],
                        [ half_length, -half_length, 0.0],
                        [-half_length, -half_length, 0.0],
                    ], dtype=np.float32)

                    # Solve PnP (returns ret, rvec, tvec)
                    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, MTX, DIST, flags=cv2.SOLVEPNP_ITERATIVE)
                    if not ok:
                        continue

                    # Extract coordinates for the controller
                    # tvec gives the position of the marker's CORNER relative to the camera
                    x_cam = tvec[0][0]
                    y_cam = tvec[1][0]
                    z_cam = tvec[2][0]

                    # Print the pose
                    print(f"Pose: x={x_cam:.2f}m, y={y_cam:.2f}m, z={z_cam:.2f}m")

                    # Draw axis: X=red, Y=green, Z=blue (length = marker_length*0.5)
                    axis = np.float32([
                        [0, 0, 0],
                        [marker_length * 0.5, 0, 0],
                        [0, marker_length * 0.5, 0],
                        [0, 0, -marker_length * 0.5],
                    ])
                    imgpts, _ = cv2.projectPoints(axis, rvec, tvec, MTX, DIST)
                    imgpts = imgpts.reshape(-1, 2).astype(int)

                    corner = tuple(img_pts[0].astype(int))
                    # X axis (red)
                    cv2.line(gray, corner, tuple(imgpts[1]), (0, 0, 255), 3)
                    # Y axis (green)
                    cv2.line(gray, corner, tuple(imgpts[2]), (0, 255, 0), 3)
                    # Z axis (blue)
                    cv2.line(gray, corner, tuple(imgpts[3]), (255, 0, 0), 3)

                    # --- PID CONTROL IMPLEMENTATION ---

                    # 1. DISTANCE CONTROL (Drone moves Forward/Backward)
                    target_dist = 3
                    error_dist = z_cam - target_dist
                    # If z_cam > 1.0 (too far), error is positive -> Move Forward (+vx)
                    self.vx = self.pid_dist.loop(error_dist)


                    # 2. LATERAL CONTROL (Drone moves Left/Right)
                    # Cam X is Positive RIGHT. Drone Y is Positive LEFT.
                    # If x_cam > 0.1 (Drone is to the left of target), we need to move Right (-vy)
                    target_x = 0
                    error_x = x_cam - target_x
                    self.vy = -self.pid_lat.loop(error_x) 


                    # 3. VERTICAL CONTROL (Drone moves Up/Down)
                    # Cam Y is Positive DOWN. Drone Z is Positive UP.
                    # If y_cam > 0.1 (Drone is too high/Target is down), we need to move Down (-vz)
                    target_y = 0
                    error_y = y_cam - target_y
                    self.vz = -self.pid_vert.loop(error_y) 


                    # 4. YAW CONTROL (Optional: Face the marker)
                    # We use the horizontal error to turn the drone
                    self.v_yaw = -self.pid_yaw.loop(error_x)


                    # 5. SAFETY CLAMPING (Limit max speed to 0.5 m/s)
                    # This prevents the drone from going crazy if the error is large
                    self.vx = float(np.clip(self.vx, -0.5, 0.5))
                    self.vy = float(np.clip(self.vy, -0.3, 0.3))
                    self.vz = float(np.clip(self.vz, -0.3, 0.3))
                    self.v_yaw = float(np.clip(self.v_yaw, -0.5, 0.5))

                    print(f"Cmds: vx={self.vx:.2f}, vy={self.vy:.2f}, vz={self.vz:.2f}")
                    
                    break
      
            else:
                print("No tag seen..")
                #The UAV stays in the same pose, it doesn't move
                self.vx = 0.0
                self.vy = 0.0
                self.vz = 0.0
                self.v_yaw = 0.0

            # Display the resulting frame
            if self.display_image:
                cv2.imshow('frame', gray)
                cv2.waitKey(3)

        except CvBridgeError as e:
            pass


def main(args=None):
    rclpy.init(args=args)

    # Wait for take off service to be ready
    action_manager = ActionManager()
    action_manager.ask_for_takeoff()
    ready_to_continue_mission = False

    # Try to takeoff, wait for the return of the service
    while rclpy.ok():
        rclpy.spin_once(action_manager)
        if action_manager.future.done():
            try:
                response = action_manager.future.result()
                if response.rc == 1:  # OK
                    print("Take off is a success !")
                    ready_to_continue_mission = True
                else:  # NOT OK
                    print("Something is wrong with the takeoff. LANDING NOW")
            except Exception as e:
                action_manager.get_logger().info("Service call failed %r" % (e,))
            break

    if ready_to_continue_mission:
        controller = Controller()
        try:
            while rclpy.ok():
                rclpy.spin_once(controller)
        except KeyboardInterrupt:
            print("Stopping the control. Ask for landing.")
        controller.destroy_node()

    # ASK FOR LANDING
    action_manager.ask_for_landing()
    while rclpy.ok():
        rclpy.spin_once(action_manager)
        if action_manager.future.done():
            try:
                response = action_manager.future.result()
                if response.rc == 1:  # OK
                    print("Landing is a success !")
                    break  # Only if landing is ok
            except Exception as e:
                action_manager.get_logger().info("Service call failed %r" % (e,))
            break

    rclpy.shutdown()