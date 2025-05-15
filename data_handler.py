from collections import deque

class DataHandler:
    def __init__(self, buffer_size=4000):
        self.buffer_size = buffer_size
        self.voltage_buffer = deque(maxlen=buffer_size)
        self.current_buffer = deque(maxlen=buffer_size)    
        self.toothrack_buffer = deque(maxlen=buffer_size)    
        self.z_axis_buffer = deque(maxlen=int(buffer_size/100))
        self.ground_buffer = deque(maxlen=int(buffer_size/100))
        self.orb_voltage_buffer = deque(maxlen=buffer_size)
        self.orb_switch_buffer = deque(maxlen=10)  # Adjusted for different sampling rate
        self.orb_tacho_buffer = deque(maxlen=10)
        # Add other buffers as needed

    def update_buffers(self, voltage_data=None, current_data=None, toothrack_data=None,
                       z_axis_data=None, ground_data=None, orb_voltage_data=None, orb_switch_data=None, orb_tacho_data=None):
        # Append voltage and current data to their buffers
        if voltage_data is not None:
            self.voltage_buffer.extend(voltage_data)
        if current_data is not None:
            self.current_buffer.extend(current_data)

        # Append toothrack and z-axis data to their buffers
        if toothrack_data is not None:
            self.toothrack_buffer.extend(toothrack_data)
        if z_axis_data is not None:
            self.z_axis_buffer.extend(z_axis_data)   
        if ground_data is not None:
            self.ground_buffer.extend(ground_data)    

        # Append orbital voltage data to its buffer
        if orb_voltage_data is not None:
            self.orb_voltage_buffer.extend(orb_voltage_data)

        # Append orbital switch and tacho data to their buffers and process them
        if orb_switch_data is not None and orb_tacho_data is not None:
            self.orb_switch_buffer.extend(orb_switch_data)
            self.orb_tacho_buffer.extend(orb_tacho_data)
            self.tacho_selfcalibration(self.orb_tacho_buffer, self.orb_switch_buffer)
            self.orb_localisation(self.orb_tacho_buffer, self.orb_switch_buffer)
    
    def reset(self):
        # Clear all buffers by reinitializing them
        self.voltage_buffer.clear()
        self.current_buffer.clear()
        self.toothrack_buffer.clear()
        self.z_axis_buffer.clear()
        self.ground_buffer.clear()
        self.orb_voltage_buffer.clear()
        self.orb_switch_buffer.clear()
        self.orb_tacho_buffer.clear()