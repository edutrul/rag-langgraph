updates = {
    k: v for k, v in {
        "language": "Ruby",
        "framework": None,
        "name": "Eduardo",
        "age": 30,
        "country": None
    }.items() if v is not None
}

print(updates)
# {'language': 'Ruby', 'name': 'Eduardo', 'age': 30}

# doing this is a much better approach rather than doing:

# INSTEAD OF DOING BELOW...
# @code...:
# updates = {}
#
# if language is not None:
#     updates["language"] = language
#
# if framework is not None:
#     updates["framework"] = framework
# We use below version much better to avoid any missing attribute with v is Not None.