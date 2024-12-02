# position_tracker.py

import numpy as np

class PositionTracker:
    def __init__(self):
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

    def position(self, toothrack_buffer, condition_dict):
        if condition_dict['AON'] == 1:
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
                initial_distance = len(mean_crossings[0]) * 1.25  # 1.25 mm per crossing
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
                        new_distance = self.Loc[-1] + 1.25  # Valid crossing detected, add 1.25 to the last value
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

    def local_velocity(self):
            """
            Calculate and update the local velocity based on movement status and location data.

            This method updates `self.velocity_list` and `self.velocity_status` by calculating the velocity
            using information about the weldhead position and the movement status. It handles cases where there's movement, no movement,
            and when averaging is required.

            Returns:
                None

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
                time_interval = (self.chunks_processed_loc - self.last_step_index) * 25 / 1000  # Convert to seconds
                #print(self.Loc[-1],self.chunks_processed_loc, self.last_step_index)
                # Safeguard against division by zero
                if time_interval == 0:
                    self.velocity_list.append(0)
                    self.velocity_status = 0
                    return

                # Calculate the position change and new velocity
                self.position_change = self.Loc[-1] - self.Loc[-2]
                new_velocity = self.position_change / time_interval
                #print(self.position_change, time_interval, new_velocity)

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
                self.last_step_index = self.chunks_processed_loc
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
            #print(self.velocity_list[-1], self.Loc[-1], self.chunks_processed_loc)


    def weldhead_movement_detection(self, meanToothrack, threshold_trend=0.5):
        if len(meanToothrack) >= 5:         
            last_5_means = np.array(meanToothrack[-5:])    
            slopes = np.abs(np.diff(last_5_means))        
            mean_slope = np.mean(slopes)           
            if mean_slope > threshold_trend:
                self.movement_status.append(1)
            else:
                self.movement_status.append(0)   
            print(self.movement_status[-1])





    

    def reset(self):
        # Reset all variables to their initial state
        self.init_pos_buffer = []
        self.positionFlag = 0
        self.mean_dist_value = 0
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
