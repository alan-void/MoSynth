using System;
using System.IO;
using AnimationTools;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;
using MotionFieldDirectionControlInput = MotionField.MotionFieldDirectionControlInput;
using Object = UnityEngine.Object;

/// <summary>
/// Builds one stick-steered demo scene per benchmarked method and dataset under Assets/Scenes/Demos,
/// from the benchmark's own character prefabs so each demo runs exactly the configuration that was
/// measured, with the path-following input swapped for the method's stick input.
/// </summary>
public static class DemoSceneBuilder
{
    private const string Folder = "Assets/Scenes/Demos";

    private static readonly (string Dataset, string Method)[] Demos =
    {
        ("Holden", "MotionMatching"), ("Holden", "MotionField"), ("Holden", "Pfnn"), ("Holden", "Lmm"),
        ("EdinburghLoco", "MotionMatching"), ("EdinburghLoco", "Pfnn"), ("EdinburghLoco", "Lmm"),
    };

    [MenuItem("MoSynth/Demos/Build Demo Scenes")]
    public static void BuildAll()
    {
        // Each demo is built in a scene opened beside the current one and closed again, so whatever is
        // open, saved or not, is left as it was.
        var open = EditorSceneManager.GetActiveScene();
        Directory.CreateDirectory(Folder);
        foreach (var (dataset, method) in Demos)
        {
            try
            {
                Build(dataset, method);
            }
            catch (Exception e)
            {
                Debug.LogError($"[Demos] {method} on {dataset}: {e.Message}");
            }
        }

        EditorSceneManager.SetActiveScene(open);
        AssetDatabase.Refresh();
    }

    private static void Build(string dataset, string method)
    {
        var prefabPath = $"Assets/Benchmarks/MethodsMixamo{dataset}/{method}_Mixamo{dataset}.prefab";
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
        if (prefab == null) throw new InvalidOperationException($"no character prefab at {prefabPath}");

        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Additive);
        EditorSceneManager.SetActiveScene(scene);
        try
        {
            Populate(scene, dataset, method, prefab);
        }
        finally
        {
            EditorSceneManager.CloseScene(scene, removeScene: true);
        }
    }

    private static void Populate(Scene scene, string dataset, string method, GameObject prefab)
    {
        var light = new GameObject("Directional Light").AddComponent<Light>();
        light.type = LightType.Directional;
        light.shadows = LightShadows.Soft;
        light.transform.rotation = Quaternion.Euler(50f, -30f, 0f);
        RenderSettings.ambientMode = AmbientMode.Trilight;

        var ground = GameObject.CreatePrimitive(PrimitiveType.Plane);
        ground.name = "Ground";
        ground.transform.localScale = new Vector3(20f, 1f, 20f);
        Object.DestroyImmediate(ground.GetComponent<Collider>());

        new GameObject("UserInput").AddComponent<UserInput>();

        var character = (GameObject)PrefabUtility.InstantiatePrefab(prefab, scene);
        character.name = $"{method} ({dataset})";
        var synthesizer = character.GetComponentInChildren<MotionSynthesisComponent>(true);
        if (synthesizer == null) throw new InvalidOperationException($"{prefab.name} has no MotionSynthesisComponent");

        SwapToStickInput(character, synthesizer, method);
        DisableRootFollow(synthesizer);

        var camera = new GameObject("Main Camera") { tag = "MainCamera" };
        camera.AddComponent<Camera>().fieldOfView = 40f;
        camera.AddComponent<AudioListener>();
        camera.transform.SetPositionAndRotation(new Vector3(0f, 4f, -10f), Quaternion.Euler(20f, 0f, 0f));
        camera.AddComponent<GroupFollowCamera>().targets.Add(synthesizer.transform);

        var path = $"{Folder}/{method}_{dataset}.unity";
        EditorSceneManager.SaveScene(scene, path);
        Debug.Log($"[Demos] wrote {path}");
    }

    /// <summary>Replaces the path-following input with the method's stick input, on the same object.</summary>
    private static void SwapToStickInput(GameObject character, MotionSynthesisComponent synthesizer, string method)
    {
        GameObject host = null;
        foreach (var behaviour in character.GetComponentsInChildren<MonoBehaviour>(true))
        {
            if (behaviour is not IMotionSynthesisSplineControlInput) continue;
            host = behaviour.gameObject;
            Object.DestroyImmediate(behaviour);
        }

        if (host == null) throw new InvalidOperationException("the character has no path-following input to replace");

        var stickType = method switch
        {
            "Pfnn" => typeof(Pfnn.PfnnDirectionControlInput),
            "MotionField" => typeof(MotionFieldDirectionControlInput),
            _ => typeof(MotionMatching.AnchoredDirectionControlInput),
        };
        var input = host.AddComponent(stickType);

        // The input binds to the synthesizer it is given, or else the one on a parent.
        var serialized = new SerializedObject(input);
        serialized.FindProperty("synthesizer").objectReferenceValue = synthesizer;
        serialized.ApplyModifiedPropertiesWithoutUndo();
    }

    /// <summary>
    /// Root following pins the character to a path target, which a stick-steered character has none of.
    /// </summary>
    private static void DisableRootFollow(MotionSynthesisComponent synthesizer)
    {
        var changed = false;
        foreach (var stage in synthesizer.stages)
        {
            if (stage is not RootFollowStage { isEnabled: true } follow) continue;
            follow.isEnabled = false;
            changed = true;
        }

        if (!changed) return;
        EditorUtility.SetDirty(synthesizer);
        PrefabUtility.RecordPrefabInstancePropertyModifications(synthesizer);
    }
}
