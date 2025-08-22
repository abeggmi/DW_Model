import numpy as np

def arc_stable(self):
    diff = np.diff(self.VoltageDownsaple)   #Calculate discrete differences along the dataset
    voltage_slope = np.abs(np.mean(diff))   #
    self.Slope_Criteria.append(voltage_slope)       
    mean_slope = np.mean(self.Slope_Criteria[-30:])
    if self.meanVoltage[-1] > 3 and mean_slope < self.threshold['USLP'] and self.condition_dict['ASA'] == 1 and self.condition_dict['AON'] == 1 and self.condition_dict['ASL'] == 0:
        self.condition_dict['ASL'] = 1


def arc_voltage(self):
    if all(voltage < 3 for voltage in self.meanVoltage[-2:]) and self.meanCurrentAbs[-1] > 15 and self.condition_dict['AON'] == 1 and self.condition_dict['AUA'] == 0 and self.condition_dict['IMO'] == 1 and self.condition_dict['PI1'] == 0 and self.condition_dict['ASA'] == 1:
        self.condition_dict['AUA'] = 1    #Arc Voltage to low
    elif all(voltage > 15 for voltage in self.meanVoltage[-2:]) and self.meanCurrentAbs[-1] > 15 and self.condition_dict['AON'] == 1 and self.condition_dict['AUA'] == 0 and self.condition_dict['IMO'] == 1 and self.condition_dict['PI1'] == 0 and self.condition_dict['ASA'] == 1:
        self.condition_dict['AUA'] = 2    #Arc Voltage to high
    elif all(3 < voltage < 15 for voltage in self.meanVoltage[-20:]) and self.condition_dict['IMO'] == 1:   # Voltage has to be betweeo 3 and 15 for 0.5 s. 
        self.condition_dict['AUA'] = 0 

def arc_off(self):
    """Arc Off"""
    if np.mean(self.meanVoltageAbs[-10:]) < 0.5 and self.condition_dict['AON'] == 1:
        self.on_weld_finished()
            