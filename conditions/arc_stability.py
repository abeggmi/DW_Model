import numpy as np

def arc_stable(self):
    diff = np.diff(self.VoltageDownsaple)   #Calculate discrete differences along the dataset
    voltage_slope = np.abs(np.mean(diff))   #
    self.Slope_Criteria.append(voltage_slope)       
    mean_slope = np.mean(self.Slope_Criteria[-30:])
    if self.meanVoltage[-1] > 3 and mean_slope < self.threshold['USLP'] and self.condition_dict['ASA'] == 1 and self.condition_dict['AON'] == 1 and self.condition_dict['ASL'] == 0:
        self.condition_dict['ASL'] = 1


def arc_voltage(self):
    if all(voltage < 3 for voltage in self.meanVoltage[-2:]) and self.meanCurrentAbs[-1] > 15 and self.condition_dict['AON'] == 1 and self.condition_dict['AUA'] == 0 and self.condition_dict['IMO'] == 1:
        self.condition_dict['AUA'] = 1    #Arc Voltage to low
    elif all(voltage > 15 for voltage in self.meanVoltage[-2:]) and self.meanCurrentAbs[-1] > 15 and self.condition_dict['AON'] == 1 and self.condition_dict['AUA'] == 0 and self.condition_dict['IMO'] == 1:
        self.condition_dict['AUA'] = 2    #Arc Voltage to high
    elif all(3 < voltage < 15 for voltage in self.meanVoltage[-20:]) and self.condition_dict['IMO'] == 1:   # Voltage has to be betweeo 3 and 15 for 0.5 s. 
        self.condition_dict['AUA'] = 0 

def arc_off(self):
    """Arc Off"""
    if np.mean(self.meanVoltageAbs[-10:]) < 0.5 and self.condition_dict['AON'] == 1:
        self.StartTime = 0
        self.ASATime = 0
        self.peak_detected = False
        self.voltage_below_35_time = None
        self.rate_of_change_calculated = False
        self.voltage_data_accumulated = np.array([], dtype=float)
        self.ASA_Criteria = []  
        self.chunks_processed = 0
        self.mean_current = None
        self.PulsingZeroCrossing = []
        self.CurrentMeanArray = []
        self.mean_dist_value = 0
        self.PulsCurrentBuffer = []
        self.init_pos_buffer = []
        self.positionFlag = 0
        self.period_time_detrended = 0
        self.positionFlagCollect = 0
        self.kmeansFlag = 0
        self.ignition_voltage_state = None
        self.analyse_counter = 0
        self.diff_voltage = []
        self.start_voltage = []
        self.candidate_indices = []

        #Z-axis calculation
        self.ZCalib = np.array([])
        self.Z_axis_calib = np.array([]) 
        self.Z_axis_min = None
        self.Z_axis_State = None
        self.Z_axis_b_values = np.array([])
        self.calibration_times = 0
        self.Z_axis_b = np.array([])
        self.AVC_Touch = 0
        
        keys_to_reset = ['AON', 'ASM', 'ASA', 'ASL', 'ASF', 'AST', 'TUR', 'AUA', 'GFR', 'GCI', 'ASQ', 'PT1', 'PT2', 'PI1', 'PI2','PV1','PV2']
        for key in keys_to_reset:
            self.condition_dict[key] = 0    


