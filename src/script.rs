//! A tiny, typed scripting language for `execute_forge_code`.
//!
//! This is deliberately not Python: a script is a list of Forge tool calls,
//! optionally binding a result to a variable for later steps.
//!
//! ```text
//! // comments are allowed
//! let made = object_create({"primitive":"cube","name":"Cube"})
//! mesh_select({"name":"Cube","mode":"face","by":"index","indices":[0]})
//! mesh_extrude_region({"name":"$made.object.name","translate":[0,0,1]})
//! ```
//!
//! Strings beginning with `$` are resolved against bound variables; the rest
//! of the string is a dotted path into the previous result (`field`, `a.b`,
//! `a.0.b`). Unknown paths produce an actionable error naming the variable.

use serde_json::{Map, Value};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub variable: Option<String>,
    pub tool: String,
    pub arguments: Value,
}

fn split_assignment(line: &str) -> Result<(Option<String>, &str), String> {
    if let Some(rest) = line.strip_prefix("let ") {
        let (name, call) = rest.split_once('=').ok_or_else(|| {
            "A `let` line needs `let name = tool({...})`.".to_string()
        })?;
        let name = name.trim();
        if name.is_empty()
            || !name.chars().next().map(|c| c.is_ascii_alphabetic() || c == '_').unwrap_or(false)
            || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return Err(format!("Invalid variable name \"{name}\"; use letters, digits and underscores."));
        }
        Ok((Some(name.to_string()), call.trim()))
    } else {
        Ok((None, line.trim()))
    }
}

fn parse_call(call: &str) -> Result<(String, Value), String> {
    let Some(open) = call.find('(') else {
        // A bare tool name means "call with no arguments".
        let tool = call.trim();
        if tool.is_empty() || !tool.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Err(format!(
                "Expected `tool({{...}})`, got \"{call}\". Each line is one Forge tool call."
            ));
        }
        return Ok((tool.to_string(), Value::Object(Map::new())));
    };
    let close = call.rfind(')').ok_or_else(|| {
        format!("Missing `)` in \"{call}\".")
    })?;
    if close < open {
        return Err(format!("Misplaced parentheses in \"{call}\"."));
    }
    let tool = call[..open].trim();
    if tool.is_empty() {
        return Err("A script line is missing its tool name.".into());
    }
    let inner = call[open + 1..close].trim();
    let arguments = if inner.is_empty() {
        Map::new()
    } else {
        let value: Value = serde_json::from_str(inner).map_err(|e| {
            format!("Tool \"{tool}\" needs a JSON object argument: {e}. Example: {tool}({{\"name\":\"Cube\"}}).")
        })?;
        value.as_object().cloned().ok_or_else(|| {
            format!("Tool \"{tool}\" arguments must be a JSON object, not {}", type_name(&value))
        })?
    };
    Ok((tool.to_string(), Value::Object(arguments)))
}

fn type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

pub fn parse(code: &str) -> Result<Vec<Step>, String> {
    let mut steps = Vec::new();
    for (index, raw) in code.lines().enumerate() {
        let line = raw.trim().trim_end_matches(';').trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        let (variable, call) = split_assignment(line)
            .map_err(|e| format!("Line {}: {e}", index + 1))?;
        let (tool, arguments) = parse_call(call)
            .map_err(|e| format!("Line {}: {e}", index + 1))?;
        if tool == "run_operations" || tool == "execute_forge_code" {
            return Err(format!(
                "Line {}: \"{tool}\" cannot be nested inside execute_forge_code. Write its tool calls as separate lines.",
                index + 1
            ));
        }
        steps.push(Step { variable, tool, arguments });
    }
    if steps.is_empty() {
        return Err("execute_forge_code needs at least one tool call, for example `object_create({\"primitive\":\"cube\"})`.".into());
    }
    Ok(steps)
}

fn resolve_string(text: &str, variables: &HashMap<String, Value>) -> Result<Value, String> {
    let mut parts = text.splitn(2, '.');
    let name = parts.next().unwrap_or("").trim_start_matches('$');
    let value = variables.get(name).ok_or_else(|| {
        format!("Script references unknown variable \"${name}\". Bind it first with `let {name} = tool({{...}})`.")
    })?;
    let mut current = value.clone();
    if let Some(path) = parts.next() {
        for segment in path.split('.') {
            current = match (&current, segment.parse::<usize>()) {
                (Value::Object(map), _) => map.get(segment).cloned().ok_or_else(|| {
                    format!("Script variable \"${name}\" has no field \"{segment}\". Call scene_get_info or object_get_info to see its fields.")
                })?,
                (Value::Array(list), Ok(index)) => list.get(index).cloned().ok_or_else(|| {
                    format!("Script variable \"${name}\" has no index {index}; the array has {} entries.", list.len())
                })?,
                _ => return Err(format!(
                    "Cannot read \"{segment}\" from script variable \"${name}\"; it is {}.",
                    type_name(&current)
                )),
            };
        }
    }
    Ok(current)
}

pub fn resolve(value: &Value, variables: &HashMap<String, Value>) -> Result<Value, String> {
    match value {
        Value::String(text) if text.starts_with('$') => resolve_string(text, variables),
        Value::Array(items) => Ok(Value::Array(
            items.iter().map(|item| resolve(item, variables)).collect::<Result<_, _>>()?,
        )),
        Value::Object(map) => {
            let mut out = Map::new();
            for (key, item) in map {
                out.insert(key.clone(), resolve(item, variables)?);
            }
            Ok(Value::Object(out))
        }
        other => Ok(other.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_comments_calls_and_bindings() {
        let steps = parse("// note\nlet made = object_create({\"primitive\":\"cube\"})\nmesh_select\n").unwrap();
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].variable.as_deref(), Some("made"));
        assert_eq!(steps[0].tool, "object_create");
        assert_eq!(steps[0].arguments["primitive"], "cube");
        assert_eq!(steps[1].tool, "mesh_select");
        assert_eq!(steps[1].arguments, json!({}));
    }

    #[test]
    fn rejects_bad_scripts_actionably() {
        let error = parse("object_create {bad}").unwrap_err();
        assert!(error.contains("tool({"));
        let error = parse("run_operations({\"operations\":[]})").unwrap_err();
        assert!(error.contains("cannot be nested"));
    }

    #[test]
    fn resolves_variable_paths() {
        let mut vars = HashMap::new();
        vars.insert("made".to_string(), json!({"object": {"name": "Cube"}, "objects": [{"id": 3}]}));
        let args = json!({"name": "$made.object.name", "id": "$made.objects.0.id"});
        let resolved = resolve(&args, &vars).unwrap();
        assert_eq!(resolved["name"], "Cube");
        assert_eq!(resolved["id"], 3);
        assert!(resolve(&json!("$nope"), &vars).is_err());
    }
}
