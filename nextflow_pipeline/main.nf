#!/home/ali/miniconda3/envs/bioinformatics/bin/nextflow

params{
    input="data/input"
    outdir="data/output"
    run= "runs/cresunet_light"
    img_per_ls=32
}

process INFER_BATCH {
    tag "${task.index}"
    publishDir "${params.outdir}", mode:"copy",pattern: "*_labels.png" // solo per i file che matchano pattern

    input:
        path list_file
        path run_dir

    output:
        path '*_labels.png'
        path 'counts_part_${task.index}.csv', emit: counts //, con etichetta counts. emit: dà un nome all'output channel: si accede come INFER_BATCH.out.counts. Senza emit:, si accede con INFER_BATCH.out[1] (per posizione). L'etichetta è più leggibile e robusta a riordini.

    script:

    //Nextflow aggiunge automaticamente la directory bin/ del progetto al PATH di ogni task.

    """
    infer_batch.py --batch ${list_file} --run ${run_dir} --out . 
    """
}

process MERGE_COUNTS {
    //pubblica tutto l'output del processo (che è solo counts.csv)
    publishDir "${params.outdir}", mode: 'copy'

    input:
        path 'parts/counts_part_*.csv'
    
    script:
    """
    head -1 $(ls parts/*.csv | head -1) > counts.csv
    tail -q -n +2 parts/counts_part_*.csv >> counts.csv 
    """
    // appende tutte le righe tranne la prima (-n +2) di ogni file. -q sopprime le intestazioni ==> file <== che tail aggiunge quando processa più file. Così l'header compare una sola volta.



    output:
        path 'counts.csv'

    }

workflow{

    pngs = Channel.fromPath("${params.input}/*.png") //cera un channel che emette un path per ogni img

    //suddivido in batch
    lists = pngs.splitText(by: params.images_per_list, file: true) //splitText è un operatore che raggruppa gli elementi del channel in blocchi di N e li scrive in file di testo (uno per blocco), emettendo un Path per ciascun file-lista.

    INFER_BATCH(lists, file(params.run))

    MERGE_COUNTS(INFER_BATCH.out.counts.collect())

}