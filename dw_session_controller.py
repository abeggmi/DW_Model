


from DW_Model.dw_algo import DW_Algorithm
from DW_Model.dw_algo_orb import DW_Algorithm_orb
from DW_Model.dw_stats import DW_Stats


class DWSessionController:
    
    def __init__(self, config, specification, technical_config):
        self.mode = 0        # 0: normal, 1: orbital
        self.config = config
        self.specification = specification
        self._technical_config = technical_config
        self.dw_stats = DW_Stats()
                
        if self.mode == 0:      # Select the algorithm based on the mode at initialization
            self.dw_algorithm = DW_Algorithm(self._technical_config)
        elif self.mode == 1:
            self.dw_algorithm = DW_Algorithm_orb(self.dw_stats)

        
    def reset(self):
        self.dw_algorithm.reset()
        self.dw_stats.reset()
        
    def setMode(self, mode):
        if (mode==0):
            print("set mode: normal")
            self.dw_algorithm = DW_Algorithm(self._technical_config)  
        else:
            print("set mode: orbital")
            self.dw_algorithm = DW_Algorithm_orb(self.dw_stats)
        
        self.mode = mode
        
    def setConfig(self,config):
        self.config = config

    def setSpec(self,spec):
        self.specification = spec
        self.dw_algorithm.set_specification(self.specification['parameter'])
        
    def startMeasurement(self): # only used in live mode
        
        # reset the algorithm
        self.dw_algorithm.reset()
        
        # if ocal value is available, add it to dw_algorithm
        if (self.mode==1):
            if (self.dw_stats.ocal_list!=[]): 
                self.dw_algorithm.setOCAL(self.dw_stats.ocal_list[-1])
        
        # create new measurement object
        self.dw_stats.createNewMeasurement()
        
    def evaluateData(self,voltage_data,current_data,toothrack_data=None, z_axis_data=None, ground_data=None, motor_voltage=None,endswitch=None,tacho_data=None):
        
        # get conditions for actual chunk
        if (motor_voltage is None):
            condition_dict = self.dw_algorithm.run(voltage_data=voltage_data,current_data=current_data,toothrack_data=toothrack_data,z_axis_data=z_axis_data,ground_data=ground_data)
        if (motor_voltage is not None and endswitch is not None and tacho_data is not None):
            condition_dict = self.dw_algorithm.run(voltage_data,current_data,motor_voltage,endswitch,tacho_data)

        # get statistics

        stats_dict=self.dw_algorithm.get_stats_dict()

              
        if self.mode == 1 and 'OCAL' in stats_dict and stats_dict['OCAL'] != 0:
            if not self.dw_stats.ocal_list:
                self.dw_stats.addOcal(stats_dict['OCAL'])
            elif self.dw_stats.ocal_list[-1] != stats_dict['OCAL']:
                self.dw_stats.addOcal(stats_dict['OCAL'])
        
        # do statistics if needed?
        
        return condition_dict
    
    def get_rolling_mean(self):
        return self.dw_algorithm.get_rolling_mean()  # Fetch from DW_Algorithm
    