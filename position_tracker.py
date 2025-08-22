# position_tracker.py

import numpy as np

from collections import deque
from scipy.signal import savgol_filter
from scipy.fft import fft, fftfreq
from scipy.signal import detrend

class PositionTracker:
    def __init__(self, technical_configuration):
        self._technical_configuration = technical_configuration
        # Initialize variables
        self.init_pos_buffer = []
        self.positionFlag = 0
        self.mean_dist_value = 0
        self.Loc = []
        self.period_time_detrended = 0
        self.positionFlagCollect = 0
        self.num_samples = None
        self.movement_status = []
        self.position_status = 0
        self.velocity_status = 0
        self.position_change = 0
        self.chunks_processed_loc = 0  
        self.last_step_index = 0       
        self.velocity_list = []        

        # Velocity
        self.last_step_index = -1
        self.velocity_list = []
               
        #Z-axis calculation
        self.ZCalib = np.array([])
        self.Z_axis_calib = np.array([]) 
        self.sensor_slope = 10.4  # Calibration slope
        self.Z_axis_min = None
        self.Z_axis_State = None
        self.Z_axis_b_values = np.array([])
        self.calibration_times = 0
        self.Z_axis_b = np.array([])
        self.ground_b = []
        self._ground_position_buffer = deque(maxlen=128)
        self.AVC_Touch = 0

    def position(self, toothrack_buffer, condition_dict):
        if condition_dict['AON'] == 1 and condition_dict['ASA'] == 2:
            toothrack_buffer = np.array(toothrack_buffer)
            self.init_pos_buffer = np.append(self.init_pos_buffer, toothrack_buffer)  # Append new data to init_pos_buffer

            # First phase: Collect data to calculate the mean value of the sinusoidal signal
            if len(self.init_pos_buffer) >= 3000 and self.positionFlag == 0 and self.positionFlagCollect == 0:
                self.positionFlagCollect = 1

            if self.positionFlagCollect == 1 and self.positionFlag != 1:
                init_pos_buffer = np.array(self.init_pos_buffer)
                fft_test = np.fft.fft(init_pos_buffer)
                self.mean_dist_value = np.real(fft_test[0]) / len(init_pos_buffer)

                mean_crossings = np.where(np.diff(np.signbit(self.init_pos_buffer - self.mean_dist_value)))
                initial_distance = len(mean_crossings[0]) * self._technical_configuration['welding']['toothrack_stepsize']
                if len(self.Loc) > 0:
                    self.Loc.append(initial_distance + self.Loc[-1])
                else:
                    self.Loc.append(initial_distance)
                self.positionFlag = 1

            # Second phase: When self.mean_dist_value is not 0 and positionFlag is 1
            if self.mean_dist_value != 0 and self.positionFlag == 1:
                # Accumulate more data points before checking for crossings
                accumulated_data = np.append(self.init_pos_buffer[-20:], toothrack_buffer)
                mean_crossings = np.where(np.diff(np.signbit(accumulated_data - self.mean_dist_value)))[0]
                minTresholdDistance = 5

                if len(mean_crossings) > 0:  # Avoid that fluctuations are counted as crossings
                    if len(self.Loc) >= minTresholdDistance and all(
                        value == self.Loc[-1] for value in self.Loc[-minTresholdDistance:]
                    ):
                        new_distance = self.Loc[-1] + self._technical_configuration['welding']['toothrack_stepsize']  # Valid crossing detected, add 1.25 to the last value
                        self.Loc.append(new_distance)
                    else:
                        self.Loc.append(self.Loc[-1])  # No valid crossing detected, append the last value again
                else:
                    self.Loc.append(self.Loc[-1])  # No crossing detected, append the last value again
        else:
            if self.mean_dist_value == 0:
                if len(self.Loc) == 0 or self.Loc[-1] == 0:
                    self.Loc.append(0)
                else:
                    self.Loc.append(self.Loc[-1])

            if self.mean_dist_value != 0:
                self.Loc.append(self.Loc[-1])

        if len(self.movement_status) > 0 and self.movement_status[-1] == 1 and self.Loc[-1] == 0:
            self.position_status = 1  # 1 = Acquire
        else:
            self.position_status = 0      

    def weldhead_movement_detection(self, meanToothrack, threshold_trend=0.5):
        if len(meanToothrack) >= 5:
            last_5_means = np.array(meanToothrack[-5:])
            slopes = np.abs(np.diff(last_5_means))
            mean_slope = np.mean(slopes)
            if mean_slope > threshold_trend:
                self.movement_status.append(1)
            else:
                self.movement_status.append(0)
            #print(self.chunks_processed_loc, self.movement_status[-1], self.velocity_list[-1], self.Loc[-1])


    def local_velocity(self, chunks_processed_loc):
            """
            Calculate and update the local velocity based on movement status and location data.

            This method updates `self.velocity_list` and `self.velocity_status` by calculating the velocity
            using information about the weldhead position and the movement status. It handles cases where there's movement, no movement,
            and when averaging is required.

            Side Effects:
                - Updates `self.velocity_list` with the new velocity.
                - Updates `self.velocity_status` based on movement and velocity data.
            """
                    
            # Check if movement has stopped
            if len(self.movement_status) > 0 and self.movement_status[-1] == 0:
                # Append 0 to the velocity list if movement status indicates no movement
                self.velocity_list.append(0)
                self.velocity_status = 0
                return  # Early exit since there's no movement

            # Check if we have enough location data to calculate velocity
            if len(self.Loc) > 2 and self.Loc[-2] != self.Loc[-1] and self.Loc[-1] != 0:
                # Calculate the time interval
                time_interval = (chunks_processed_loc - self.last_step_index) * 25 / 1000  # Convert to seconds
                # Safeguard against division by zero
                if time_interval == 0:
                    self.velocity_list.append(0)
                    self.velocity_status = 0
                    return

                # Calculate the position change and new velocity
                self.position_change = self.Loc[-1] - self.Loc[-2]
                new_velocity = self.position_change / time_interval

                if self.last_step_index != -1:
                    if len(self.velocity_list) > 0:
                        last_velocity = self.velocity_list[-1]
                        if last_velocity == 0:
                            # Do not average; append the new velocity directly
                            self.velocity_list.append(new_velocity)
                        else:
                            # Average the new velocity with the last velocity
                            averaged_velocity = (new_velocity + last_velocity) / 2
                            self.velocity_list.append(averaged_velocity)
                    else:
                        # velocity_list is empty; append the new velocity
                        self.velocity_list.append(new_velocity)
                else:
                    # last_step_index is -1; append 0 to velocity_list
                    self.velocity_list.append(0)

                # Update the last step index to the current processed chunk
                self.last_step_index = chunks_processed_loc
            else:
                # If the last two positions are the same, keep the last velocity
                if len(self.velocity_list) == 0:
                    self.velocity_list.append(0)  # No previous velocity; append 0
                else:
                    self.velocity_list.append(self.velocity_list[-1])  # Append the last known velocity

            # Update the velocity status based on movement status and current velocity
            if len(self.movement_status) > 0 and self.movement_status[-1] == 1 and self.velocity_list[-1] == 0:
                self.velocity_status = 1  # Acquire
            else:
                self.velocity_status = 0
            


    def process_z_axis_data_old(self, z_axis_buffer, voltage_data, condition_dict):
        if voltage_data.size == 0 or z_axis_buffer.size == 0:
            # Insufficient data to process
            return
        z_data_chunk = np.array(z_axis_buffer)  
        
        if self.Z_axis_min is None: #self.Al_min is the constant b in the equation y=a*x+b. If we don't have that number, only y=a*x is saved
            self.Z_axis_calib = np.append(self.Z_axis_calib, 0)
        else:
            self.Z_axis_calib = np.append(self.Z_axis_calib, z_data_chunk - self.Z_axis_b[-1])
                                
        if self.Z_axis_State is None and condition_dict['ASA'] == 1 and condition_dict['ASM'] == 2: #add condition_dict['ASM'] == 2, so the arc lenght calibration only runs when a Touch arc start is established.
            self.Z_axis_State = "Listening"

        elif self.Z_axis_State == "Listening":
            self.ZCalib = np.append(self.ZCalib, z_data_chunk)  #self.Calib is a list of sensor data from the beginning of the peak until AON, used to determine the calibration constant b afterwards.
            below_10_indices = np.where(voltage_data < 10)[0]
            if below_10_indices.size > 0 and len(self.Z_axis_b) == 0:
                first_index_below_10 = below_10_indices[0]
                z_axis_index = ((first_index_below_10 // 100))
                self.Z_axis_b = np.append(self.Z_axis_b, z_axis_buffer[z_axis_index])

            if condition_dict['ASA'] == 1 and condition_dict['AON'] == 1:
                self.calibration_times += 1
                if self.calibration_times == 120:
                    self.Z_axis_State = "Calib"

        elif self.Z_axis_State == "Calib"and len(self.Z_axis_b) > 1:  #add len(self.Z_axis_b) > 1, so the algorithm will not calibrate the dignal if there is no signal.
            window_size = 11
            poly_order = 3
            self.ZCalib = savgol_filter(self.ZCalib, window_size, poly_order) #Savitzky-Golay filter to avoid outliers
            self.Z_axis_min = np.min(self.ZCalib)  #self.Al_min is the constant b of the ecuation y= a*x + b
            self.Z_axis_State = "Running"
            self.Z_axis_b_values = np.append(self.Z_axis_b_values, self.Z_axis_b[-1])
            self.AVC_Touch = np.abs(self.Z_axis_b[-1] - self.Z_axis_min)
            if len(self.Z_axis_b_values) == 1: #we storage all the b values for further calculations. Additionally works as a calibration counter, to apply the calibration for all the previous data only in the first peak. 
                self.Z_axis_calib = self.Z_axis_calib - self.Z_axis_b[-1]  #We take the raw signal multiplied by the slope y=a*x and add b (calibration constant) to all previuos array indices.

    def process_z_axis_data_uneven_ground(self, z_axis_buffer, ground_level_buffer, voltage_data, condition_dict):
        """
        Process z axis data under the assumption that the unevenness of the welding surface is much worse than that  of the guide rail.
        requires a large ground_position_buffer size depending on welding speed and the distance between the electrode and the ground refrence sensor.
        """
        sensor_distance = float(self._technical_configuration["sensors"]["laser_offset"])  # [mm]
        if voltage_data.size == 0 or z_axis_buffer.size == 0:
            # Insufficient data to process
            return
        
        self._ground_position_buffer.append(np.mean(ground_level_buffer))
        z_data_chunk = np.array(z_axis_buffer)  
        
        if self.Z_axis_min is None: #self.Al_min is the constant b in the equation y=a*x+b. If we don't have that number, only y=a*x is saved
            self.Z_axis_calib = np.append(self.Z_axis_calib, 0)
        else:  # Running state after calibration
            if self.Loc[-1] > sensor_distance:
                index_offset = np.argmax(np.array(self.Loc) >= self.Loc[-1] - sensor_distance)  # first acquired position greater than the sensor offset
                previous_index = -(len(self.Loc) - index_offset)
                if len(self._ground_position_buffer) > abs(previous_index):
                    self.Z_axis_calib = np.append(self.Z_axis_calib, (z_data_chunk - self.Z_axis_b[-1]) - (self._ground_position_buffer[previous_index] - self.ground_b[-1]))
                                
        if self.Z_axis_State is None and condition_dict['ASA'] == 1 and condition_dict['ASM'] == 2: #add condition_dict['ASM'] == 2, so the arc lenght calibration only runs when a Touch arc start is established.
            self.Z_axis_State = "Listening"

        elif self.Z_axis_State == "Listening":
            self.ZCalib = np.append(self.ZCalib, z_data_chunk)  #self.Calib is a list of sensor data from the beginning of the peak until AON, used to determine the calibration constant b afterwards.
            below_10_indices = np.where(voltage_data < 10)[0]
            if below_10_indices.size > 0 and len(self.Z_axis_b) == 0:
                first_index_below_10 = below_10_indices[0]
                z_axis_index = ((first_index_below_10 // 100))
                self.Z_axis_b = np.append(self.Z_axis_b, z_axis_buffer[z_axis_index])
                self.ground_b.append(ground_level_buffer[z_axis_index])

            if condition_dict['ASA'] == 1 and condition_dict['AON'] == 1:
                self.calibration_times += 1
                if self.calibration_times == 120:
                    self.Z_axis_State = "Calib"

        elif self.Z_axis_State == "Calib"and len(self.Z_axis_b) >= 1:  #add len(self.Z_axis_b) > 1, so the algorithm will not calibrate the signal if there is no signal.
            window_size = 11
            poly_order = 3
            self.ZCalib = savgol_filter(self.ZCalib, window_size, poly_order) #Savitzky-Golay filter to avoid outliers
            self.Z_axis_min = np.min(self.ZCalib)  #self.Al_min is the constant b of the ecuation y= a*x + b
            self.Z_axis_State = "Running"
            self.Z_axis_b_values = np.append(self.Z_axis_b_values, self.Z_axis_b[-1])
            self.AVC_Touch = np.abs(self.Z_axis_b[-1] - self.Z_axis_min)

    def process_z_axis_data(self, z_axis_buffer, ground_level_buffer, voltage_data, condition_dict):
        if voltage_data.size == 0 or z_axis_buffer.size == 0:
            # Insufficient data to process
            return
        
        z_data_chunk = np.array(z_axis_buffer)  
        ground_chunk = np.array(ground_level_buffer)
        self._ground_position_buffer.append(ground_chunk)
        
        if self.Z_axis_min is None: #self.Al_min is the constant b in the equation y=a*x+b. If we don't have that number, only y=a*x is saved
            self.Z_axis_calib = np.append(self.Z_axis_calib, 0)
        else:  # Running state after calibration
            self.Z_axis_calib = np.append(self.Z_axis_calib, (z_data_chunk - self.Z_axis_b[-1]) - np.mean((self._ground_position_buffer - self.ground_b[-1])))
                                
        if self.Z_axis_State is None and condition_dict['ASA'] == 1 and condition_dict['ASM'] == 2: #add condition_dict['ASM'] == 2, so the arc lenght calibration only runs when a Touch arc start is established.
            self.Z_axis_State = "Listening"

        elif self.Z_axis_State == "Listening":
            self.ZCalib = np.append(self.ZCalib, z_data_chunk)  #self.Calib is a list of sensor data from the beginning of the peak until AON, used to determine the calibration constant b afterwards.
            below_10_indices = np.where(voltage_data < 10)[0]
            if below_10_indices.size > 0 and len(self.Z_axis_b) == 0:
                first_index_below_10 = below_10_indices[0]
                z_axis_index = ((first_index_below_10 // 100))
                self.Z_axis_b = np.append(self.Z_axis_b, z_axis_buffer[z_axis_index])
                self.ground_b.append(np.mean(self._ground_position_buffer))

            if condition_dict['ASA'] == 1 and condition_dict['AON'] == 1:
                self.calibration_times += 1
                if self.calibration_times == 120:
                    self.Z_axis_State = "Calib"

        elif self.Z_axis_State == "Calib"and len(self.Z_axis_b) >= 1:  #add len(self.Z_axis_b) > 1, so the algorithm will not calibrate the signal if there is no signal.
            window_size = 11
            poly_order = 3
            self.ZCalib = savgol_filter(self.ZCalib, window_size, poly_order) #Savitzky-Golay filter to avoid outliers
            self.Z_axis_min = np.min(self.ZCalib)  #self.Al_min is the constant b of the ecuation y= a*x + b
            self.Z_axis_State = "Running"
            self.Z_axis_b_values = np.append(self.Z_axis_b_values, self.Z_axis_b[-1])
            self.AVC_Touch = np.abs(self.Z_axis_b[-1] - self.Z_axis_min)

    def reset(self):
        # Reset all variables to their initial state
        self.init_pos_buffer = []
        self.positionFlag = 0
        self.mean_dist_value = 0
        self._tooth_steps = 0
        self.Loc = []
        self.period_time_detrended = 0
        self.positionFlagCollect = 0
        self.num_samples = None
        self.movement_status = []
        self.meanToothrack = []
        self.position_status = 0
        self.velocity_status = 0
        self.position_change = 0
        self.chunks_processed_loc = 0
        self.last_step_index = -1
        self.velocity_list = []

        #Z-axis calculation
        self.ZCalib = np.array([])
        self.Z_axis_calib = np.array([]) 
        self.sensor_slope = 10.4  # Calibration slope
        self.Z_axis_min = None
        self.Z_axis_State = None
        self.Z_axis_b_values = np.array([])
        self.calibration_times = 0
        self.Z_axis_b = np.array([])
        self.ground_b = []
        self._ground_position_buffer.clear()
        self.AVC_Touch = 0
