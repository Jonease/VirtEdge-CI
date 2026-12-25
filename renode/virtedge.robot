*** Settings ***
Library               OperatingSystem

*** Variables ***
${ELF}                ${CURDIR}/../firmware/build/virtedge.elf
${REPL}               ${CURDIR}/virtedge.repl
${UART}               sysbus.usart2
${UART_LOG}           ${CURDIR}/../build/uart_output.jsonl

*** Keywords ***
Create VirtEdge Machine
    Execute Command           using sysbus
    Execute Command           mach create "virtedge"
    Execute Command           machine LoadPlatformDescription @${REPL}
    Execute Command           cpu PerformanceInMips 168
    Execute Command           sysbus LoadELF @${ELF}

*** Test Cases ***
Should Complete INT8 Bearing Anomaly Inference Over UART
    Remove File               ${UART_LOG}
    Create VirtEdge Machine
    Execute Command           ${UART} CreateFileBackend @${UART_LOG} true
    Create Terminal Tester    ${UART}  defaultPauseEmulation=true

    Start Emulation

    Wait For Line On Uart     "boot":true.*"rc":\\[0,0\\]  treatAsRegex=true  timeout=10
    Wait For Line On Uart     "done":true.*"n":[1-9][0-9]*.*"errors":0  treatAsRegex=true  timeout=120

    ${instr}=                 Execute Command  cpu ExecutedInstructions
    Log To Console            Executed instructions: ${instr.strip()}
