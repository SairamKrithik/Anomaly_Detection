"""
ENTITY STATE MODULE
===================
Manages in-memory rolling state dictionaries for entities and IPs during live scoring.
"""

import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from feature_engineering import EntityFeatureState, IPFeatureState, POPULATION_DEFAULTS


def init_entity_states() -> tuple[dict, dict]:
    """
    Initializes empty entity_states and ip_states dictionaries.
    """
    return {}, {}


def get_or_create_entity_state(entity_id: str, entity_type: str, entity_states: dict) -> EntityFeatureState:
    """
    Retrieves or instantiates EntityFeatureState for an entity.
    """
    if entity_id not in entity_states:
        entity_states[entity_id] = EntityFeatureState(entity_id, entity_type)
    return entity_states[entity_id]


def get_or_create_ip_state(source_ip: str, ip_states: dict) -> IPFeatureState:
    """
    Retrieves or instantiates IPFeatureState for an IP.
    """
    if source_ip not in ip_states:
        ip_states[source_ip] = IPFeatureState(source_ip)
    return ip_states[source_ip]
