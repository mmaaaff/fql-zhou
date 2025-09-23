from agents.fql import FQLAgent
from agents.fql_awfm import FQLAWFMAgent
from agents.fql_ppo import FQLPPOAgent
from agents.ifql import IFQLAgent
from agents.iql import IQLAgent
from agents.rebrac import ReBRACAgent
from agents.sac import SACAgent

agents = dict(
    fql=FQLAgent,
    fql_ppo=FQLPPOAgent,
    fql_awfm=FQLAWFMAgent,
    ifql=IFQLAgent,
    iql=IQLAgent,
    rebrac=ReBRACAgent,
    sac=SACAgent,
)
