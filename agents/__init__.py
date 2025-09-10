from agents.fql import FQLAgent
from agents.fql_ppo import FQLPPOAgent
from agents.ifql import IFQLAgent
from agents.iql import IQLAgent
from agents.rebrac import ReBRACAgent
from agents.sac import SACAgent
from agents.fql_ppo_tt import FQLPPOAgent_tt

agents = dict(
    fql=FQLAgent,
    fql_ppo=FQLPPOAgent,
    fql_ppo_tt=FQLPPOAgent_tt,
    ifql=IFQLAgent,
    iql=IQLAgent,
    rebrac=ReBRACAgent,
    sac=SACAgent,
)
