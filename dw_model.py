
from DW_Model.dw_algo import DW_Algorithm
from DW_Model.dw_stats import DW_Stats


class DWModel:
    
    def __init__(self, config):
        self.mode = 1        # 0: normal, 1: orbital
        self.config = config
        self.dw_algorithm = DW_Algorithm()
        self.dw_stats = DW_Stats()         # DW_Stats contains a list of DW_Measurement objects
        
    def reset(self):
        self.dw_algorithm.reset()
        self.dw_stats.reset()
        
    def setMode(self, mode):
        if (mode==0):
            print("set mode: normal")
        else:
            print("set mode: orbital")
        
        self.mode = mode
        
    def setConfig(self,config):
        self.config = config
        
    def startMeasurement(self): # only used in live mode
        
        # reset the algorithm
        self.dw_algorithm.reset()
        
        # if ocal value is available, add it to dw_algorithm
        if (self.dw_stats.ocal_list!=[]): 
            self.dw_algorithm.setOCAL(self.dw_stats.ocal_list[-1])
        
        # create new measurement object
        self.dw_stats.createNewMeasurement()
        
    def evaluateData(self,voltage_data,current_data,motor_voltage=None,endswitch=None,tacho_data=None):
        
        # get conditions for actual chunk
        if (motor_voltage is None):
            condition_dict = self.dw_algorithm.run(voltage_data,current_data)
        if (motor_voltage is not None and endswitch is not None and tacho_data is not None):
            condition_dict = self.dw_algorithm.run(voltage_data,current_data,motor_voltage,endswitch,tacho_data)

        # get statistics

        stats_dict=self.dw_algorithm.get_stats_dict()
        
        if stats_dict['OCAL']!=0:
            if (self.dw_stats.ocal_list==[]):
                self.dw_stats.addOcal(stats_dict['OCAL'])
            elif(self.dw_stats.ocal_list[-1]!=stats_dict['OCAL']):
                self.dw_stats.addOcal(stats_dict['OCAL'])
                

        
        # do statistics if needed?
        
        return condition_dict
    
    