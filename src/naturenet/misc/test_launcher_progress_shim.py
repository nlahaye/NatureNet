"""naturenet.misc.launcher_progress is a compatibility alias for local_launcher.progress."""


def test_progress_shim_is_the_same_module():
    import local_launcher.progress as impl
    import local_launcher.progress as shim
    assert shim is impl and shim.main is impl.main


def test_drivers_use_standalone_launcher():
    import inspect

    from naturenet.drivers import audit, resources
    for mod in (audit, resources):
        src = inspect.getsource(mod)
        assert ("from local_launcher import load_plan" in src or "from local_launcher.launcher import load_plan" in src) \
            and "sit_fuse.local_launcher" not in src
