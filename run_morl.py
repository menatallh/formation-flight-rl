import numpy as np
import scipy as sp



def rtn_periodic_force_free_motion(a, de, di, du, alpha, beta, t):

  n = 1./np.sqrt( a**3 / 3.986e14 )
  x = - a * de * np.cos( n*t - alpha)
  y = 2. * a * de * np.sin( n*t - alpha) + a * du
  z = a * di *np.sin( n*t - beta)

  vx = a * de * n * np.sin( n*t - alpha)
  vy = 2. * a * de *n * np.cos( n*t - alpha )
  vz = a * di * n * np.cos( n *t - beta )

  return np.array([x,y,z,vx,vy,vz])


import gymnasium as gym
from gymnasium import spaces
from scipy.integrate import RK45
from functools import partial
from abc import ABC, abstractmethod
import numpy as np
from stable_baselines3 import SAC
import gymnasium as gym
from gymnasium import spaces



from gymnasium.spaces import Box
import numpy as np
import numpy as np
#import gym
#from gym import spaces




import numpy as np
#import gym
#from gym import spaces
class DynamicsInterface(ABC):
    @abstractmethod
    def integrate(self, dt: float, state: np.array, action: np.array, reference: np.array) -> (np.array, np.array):

        pass

class HCWDynamics(DynamicsInterface):
    def __init__(self):
        n = np.sqrt(3.986e14 / 7e6**3)
        self.A = np.array([[0., 0., 0., 1., 0., 0.],
                           [0., 0., 0., 0., 1., 0.],
                           [0., 0., 0., 0., 0., 1.],
                           [3.*n**2, 0., 0., 0., 2.*n, 0.],
                           [0., 0., 0., -2.*n, 0., 0.],
                           [0., 0., -n**2., 0., 0., 0.]])
        self.B = np.array([[0., 0., 0.],
                           [0., 0., 0.],
                           [0., 0., 0.],
                           [1., 0., 0.],
                           [0., 1., 0.],
                           [0., 0., 1.]])
    ########  change the max thrust to max 25e-6
    def integrate(self, dt: float, state: np.array, action: np.array) :
        def dynamics_fun(t, x, u):
            #u = np.clip(u, -25e-6, 25e-6)
            u = u * 25e-5
            xdot = self.A @ x + self.B @ u
            return xdot

        solver = RK45(fun=partial(dynamics_fun, u=action), t0=0, y0=state, t_bound=dt)
        solver.step()
        while solver.status != 'finished':
            solver.step()
        state = solver.y.reshape((6,))


        return state

class BaseRewardFunction:
    def __init__(self, state_low, state_high, target_threshold=1.0):
        self.state_low = np.array(state_low)
        self.state_high = np.array(state_high)
        self.target_threshold = target_threshold  # Radius for considering target reached

    def is_state_within_bounds(self, state):
        return np.all(state >= self.state_low) and np.all(state <= self.state_high)

    def calculate(self, state, target, action, n_steps):
        raise NotImplementedError


class LinearScaler:
    def __init__(self, low, high):

        self.low = np.array(low, dtype=np.float64)
        self.high = np.array(high, dtype=np.float64)

    def scale(self, state):

      return 2 * (state - self.low) / (self.high - self.low) - 1

    def unscale(self, scaled_state):

        return (scaled_state + 1) * (self.high - self.low) / 2 + self.low

import numpy as np

class BaseSuccessChecker:
    def __init__(self, target_state, low, high, threshold=5.):

        self.target_state = np.array(target_state)
        self.low = np.array(low)
        self.high = np.array(high)
        self.threshold = threshold
        self.original_target = np.copy(self.target_state)  # Save for reset

    def reset(self):
        self.target_state = np.copy(self.original_target)

    def check_success_and_failure(self, current_state):

        raise NotImplementedError("Subclasses must implement this method.")

    def check_bounds(self, current_state):  ##### to check for faliure outside possible states

        return np.any(current_state < self.low) or np.any(current_state > self.high)


class ProximitySuccessChecker(BaseSuccessChecker):
    def __init__(self,low, high,scaler, threshold=5.):

        super().__init__(low, high, threshold)
        self.scaler=scaler
        self.success_counter = 0
        self.pos_threshold=0.004
        self.vel_threshold=0.01

    def check_success_and_failure(self, current_state,target_state):
        #target_state=target_state.sample()
       
        current_state_unscaled =self.scaler.unscale(current_state)
        #print(current_state_unscaled,current_state,np.linalg.norm(current_state_unscaled),np.linalg.norm(current_state))
        
        failure = self.check_bounds(current_state_unscaled)
        #print(failure)
        pos_error_vec = current_state[:3] - target_state[:3]
        vel_error_vec = current_state[3:] - target_state[3:]
        pos_error= np.linalg.norm(pos_error_vec)
        vel_error=np.linalg.norm(vel_error_vec)

        #print(pos_error/1000,vel_error/100)        
        
        if self.success_counter > 8 and  self.pos_threshold >0.002 :###and vel_threshold <0.001:
          self.pos_threshold =self.pos_threshold -0.001
          self.vel_threshold =self.vel_threshold -0.001
          self.success_counter=0
        elif self.success_counter > 15 and  self.pos_threshold >0.0015 :###and vel_>
          self.pos_threshold =self.pos_threshold -0.0001
          self.vel_threshold =self.vel_threshold -0.0001
          self.success_counter=0

        

        
        success= pos_error <= self.pos_threshold and vel_error <= self.vel_threshold
        if success :
          print(success)
          self.success_counter +=1
          print(self.vel_threshold,'ps.......................................')

        return success, failure


#
class BaseStartingState:
    def __init__(self, state_dim):

        self.state_dim = state_dim

    def sample(self):

        raise NotImplementedError("Subclasses must implement this method.")

    def validate_state_dim(self, state):

        if len(state) != self.state_dim:
            raise ValueError(
                f"State dimension {len(state)} does not match expected dimension {self.state_dim}."
            )

class FixedStartingState(BaseStartingState):
    def __init__(self, state_dim, fixed_state):

        super().__init__(state_dim)
        self.fixed_state = np.array(fixed_state)

        # Validate fixed state
        self.validate_state_dim(self.fixed_state)

    def sample(self):

        return self.fixed_state



import numpy as np

import numpy as np

class BoundedRewardFunctionScaled():
    def __init__(self, a: float = 7e6, max_r_in_plane: float = 100.0, max_r_out_plane: float = 100.0,
                 max_along_track_diff: float = 100.0, max_stage: int = 10):
        self.a = a
        self.max_position = max_r_in_plane
        self.max_velocity = 0.1
        self.max_stage = max_stage
        self.curriculum_stage = 1
        self.max_thrust = 25e-5
        self.success_counter = 0

        # Emphasize y-axis
        self.pos_axis_weights = np.array([1.0, 2.0, 1.0])
        self.vel_axis_weights = np.array([1.0, 2.0, 1.0])
        self.pos_threshold=0.004
        self.vel_threshold=0.01

    def _directional_velocity_reward(self, pos_error_vec, vel):
        pos_error_norm = np.linalg.norm(pos_error_vec)
        vel_norm = np.linalg.norm(vel)
        pos_error_threshold = 0.01  # tune this as needed
        if  pos_error_norm < pos_error_threshold or pos_error_norm < 1e-8 or vel_norm < 1e-8:
           return 0.0

        # Cosine similarity: dot product of normalized vectors
        cos_theta = np.dot(-pos_error_vec, vel) / (pos_error_norm * vel_norm)

        # Normalize to [0, 1]: cos(θ) ∈ [-1, 1] → (cos(θ) + 1) / 2 ∈ [0, 1]
            

        return max(0,cos_theta)

    
    def calculate(self, scaled_state, scaled_target_state, scaled_action, n):
      pos = scaled_state[:3]
      vel = scaled_state[3:]
      pos_target = scaled_target_state[:3]
      vel_target = scaled_target_state[3:]

      pos_error_vec = pos - pos_target
      vel_error_vec = vel - vel_target

      # Axis-weighted squared errors
      weighted_pos_error = np.linalg.norm(np.dot(pos_error_vec, self.pos_axis_weights))
      weighted_vel_error = np.linalg.norm(np.dot(vel_error_vec, self.vel_axis_weights))
             # --- Gain factors to amplify small scaled errors ---
      #epsilon = 1e-6
      #pos_reward = 1 / (1 + weighted_pos_error + epsilon)
      #vel_reward = 1 / (1 + weighted_vel_error + epsilon)

      # Directional reward (in [-1, 1]), then normalize to [0, 1]
      directional_vel_r = self._directional_velocity_reward(pos_error_vec, vel)
      directional_vel_r = (directional_vel_r + 1.0) / 2.0

      # Curriculum stage weighting
      stage_factor = self.curriculum_stage / self.max_stage
     
      # Weight assignment
      w_pos = 1  #* (1 - stage_factor)
      w_vel = 0.4 #* (1 - stage_factor)
      w_dir = 0.3 * stage_factor  # emphasize directional reward over time
      pos_reward=1-(weighted_pos_error/100)
      vel_reward=1-(weighted_vel_error/10)

      # Total reward
      reward = w_pos * pos_reward # + w_vel * vel_reward # w_dir * directional_vel_r
      if n%1000 == 0 :
          print(w_pos * pos_reward ,w_vel * vel_reward ,w_dir * directional_vel_r)
          print(np.linalg.norm(pos_error_vec),np.linalg.norm(vel_error_vec)) 

      
      if self.success_counter > 8 and  self.pos_threshold >0.002 :###and vel_threshold <0.001:
          self.pos_threshold =self.pos_threshold -0.001
          vel_threshold =self.vel_threshold -0.001
          self.success_counter=0

          if n%100 == 0 :

              print('threshold',self.pos_threshold,self.vel_threshold,self.success_counter)



      elif self.success_counter > 15 and  self.pos_threshold > 0.0015 :###and vel>
          self.pos_threshold =self.pos_threshold -0.0001
          self.vel_threshold =self.vel_threshold -0.0001
          self.success_counter=0


         
      # Precision bonus
      if np.linalg.norm(pos_error_vec) <= self.pos_threshold: #and np.linalg.norm(vel_error_vec) <= self.vel_threshold:
          reward += 2.0
          self.success_counter += 1
          print('got a bonus',self.success_counter,self.pos_threshold)  

     
      return float(np.clip(reward, -5, 5))  # bounded output
        

        


    def generate_curriculum_hcw_state(self, a: float = 7e6):

        n = np.sqrt(3.986e14 / a**3)

        max_position=self.max_position
        stage_factor = 1 / (1 + np.exp(-0.5*(self.curriculum_stage - self.max_stage/2)))
        #stage_factor = self.curriculum_stage / self.max_stage
        max_r = stage_factor * max_position

        de = np.random.uniform(-max_r, max_r) / a
        di = np.random.uniform(-max_r, max_r) / a
        du = np.random.normal(0, max_r/3) / a  # 3σ ~ max_r



        alpha = np.random.uniform(0, np.pi)
        beta = np.random.uniform(0, np.pi)
        mu = 3.986004418e14
        n = np.sqrt(mu / a**3)
        T = 2 * np.pi / n
        t = np.random.uniform(0, T)


        return rtn_periodic_force_free_motion(a, de, di, du, alpha, beta, t)

    def advance_curriculum(self):
        if self.curriculum_stage < self.max_stage:
            self.curriculum_stage += 1








import numpy as np

class HCWGym(gym.Env):
    def __init__(
        self,
        #starting_state,
        success_checker,
        reward_function,
        dynamics,
        target_state,
        state_scaler,
        observation_space: spaces.Box,
        max_steps: int = 1000,
        direction_penalty=None,
        increasing_penalty=None,
    ):
        #self.starting_state = starting_state
        self.success_checker = success_checker
        self.reward_function = reward_function
        self.dynamics = dynamics
        self.target_state = target_state
        self.state_scaler = state_scaler
        self.max_steps = max_steps

        self.n = 0
        self.scaled_state = None
        self.state = None
        self.action_space = spaces.Box(-1,1, shape=(3,), dtype=np.float32)  # Action space normalized to [-1, 1]
        self.observation_space = observation_space  # State space
        self.direction_penalty = direction_penalty
        self.increasing_penalty = increasing_penalty
        self.dt = 60  # Time step for dynamics integration

    def reset(self, seed=None, **kwargs):
       # def reset(self):
       self.n = 0
       self.success_checker.reset()
       #print('reseting ........')
       # Generate initial state based on curriculum
       state = self.reward_function.generate_curriculum_hcw_state()
       #print(self.reward_function.curriculum_stage)
       #print("Initial state:", state)  # Debug line

       info={}
       self.state = state
       return self.state,info


    def close(self):
        return super().close()

    def step(self, action):
        self.n += 1

        self.state = self.dynamics.integrate(
        dt=self.dt,
        state=self.state,
        action=action
        )
        scaled_state = self.state_scaler.scale(self.state)
        #print(scaled_state,'.................')
        scaled_target_state = self.state_scaler.scale(self.target_state.sample())
        #print(scaled_state-scaled_target_state,'difference .........',np.linalg.norm(scaled_state[:3]-scaled_target_state[:3]),np.linalg.norm(scaled_state[3:]-scaled_target_state[3:]))


        reward = self.reward_function.calculate(
        scaled_state,
        scaled_target_state,
        action,
        self.n,

        )

        success, failure = self.success_checker.check_success_and_failure(
        scaled_state,
        scaled_target_state
        )


        done = self.n >= self.max_steps or success


        terminated = success  #or failure  # Natural end
        truncated = self.n >= self.max_steps  # Timeout
        info = {"success": success, "failure": failure}
        #print(f"Step {self.n}: terminated={terminated}, truncated={truncated}, success={success}, failure={failure}")
        return self.state, reward, terminated, truncated, info  # 5 outputs


        


from stable_baselines3.common.callbacks import BaseCallback

class CurriculumCallback(BaseCallback):
    def __init__(self, reward_function, advance_every_n_steps=100_000, verbose=1):
        super().__init__(verbose)
        self.reward_function = reward_function
        self.advance_every_n_steps = advance_every_n_steps

    def _on_step(self):
        if self.num_timesteps % self.advance_every_n_steps == 0:
            self.reward_function.advance_curriculum()
            if self.verbose:
                print(f"Curriculum advanced to stage {self.reward_function.curriculum_stage}")
        return True




import numpy as np

state_dim = 6
scaler_low = np.array([-1000.0, -1000.0, -1000.0, -0.5, -0.5, -0.5])
scaler_high = np.array([1000.0, 1000.0, 1000.0, 0.5, 0.5, 0.5])


state_low = np.array([-10.0, -1000.0, -100.0, -0.1, -0.1, -0.1])
state_high = np.array([10.0, 1000.0, 100.0, 0.1, 0.1, 0.1])
state_scaler = LinearScaler(scaler_low, scaler_high)

target_state = FixedStartingState(state_dim, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))


my_reward_function = BoundedRewardFunctionScaled()


curriculum_callback = CurriculumCallback(reward_function=my_reward_function, advance_every_n_steps=100_000)


from stable_baselines3 import PPO
import matplotlib.pyplot as plt

# Create the environment
env = HCWGym(
    #starting_state=starting_state,
    success_checker=ProximitySuccessChecker(scaler_low,scaler_high,state_scaler,0.01),
    reward_function=my_reward_function,
    dynamics=HCWDynamics(),
    target_state=target_state,
    state_scaler=state_scaler,
    max_steps=1000,
    observation_space=spaces.Box(low=scaler_low ,high=scaler_high, shape=(6,), dtype=np.float32),

)



model = SAC("MlpPolicy", env, verbose=1, learning_rate=3e-4, batch_size=256, gamma=0.99,tau=0.005 ,device="cuda" ) # <- Force use of CPU)
model.learn(total_timesteps=1000_000,callback=curriculum_callback)


import os
from stable_baselines3 import SAC

# Create directory if it doesn't exist
save_dir = "sac_model"
os.makedirs(save_dir, exist_ok=True)

# Save model and replay buffer
model.save(f"{save_dir}/sac_fflight")
