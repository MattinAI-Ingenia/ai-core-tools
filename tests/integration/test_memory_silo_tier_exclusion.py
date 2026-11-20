"""Agent-memory silos never count against the tier silo quota and are never frozen (AD-2).

Separate module: the ``saas_env`` fixture reloads deployment-mode modules (same reason as test_temp_silo_tier_exclusion).
"""
from models.silo import Silo, SiloType
from tests.factories import MemoryFactory, configure_factories
from tests.integration.test_downgrade_freeze import pro_user, saas_env, tier_config  # noqa: F401  (fixtures)


def test_memory_silos_are_not_counted_by_the_quota_nor_frozen(db, pro_user, saas_env):  # noqa: F811
    from models.subscription import SubscriptionTier
    from services.freeze_service import FreezeService
    from services.tier_enforcement_service import TierEnforcementService

    app = pro_user["app"]
    configure_factories(db)
    memory = MemoryFactory(app=app)
    db.flush()
    pro_user["sub"].tier = SubscriptionTier.FREE  # free: 2 silos
    for i in range(3):
        db.add(Silo(name=f"mem{i}", app_id=app.app_id, silo_type=SiloType.MEMORY.value, memory_id=memory.memory_id,
                    user_id=pro_user["user"].user_id if i == 0 else None,
                    external_id=None if i == 0 else str(i) * 64))
    db.flush()
    TierEnforcementService.check_resource_limit(db, app.app_id, "silos")  # 3 memory silos, none counted
    FreezeService.apply_freeze(db, pro_user["user"].user_id, "free")
    db.flush()
    db.expire_all()
    assert not any(s.is_frozen for s in db.query(Silo).filter(Silo.app_id == app.app_id))
